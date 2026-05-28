"""Salary dataset adapter for MMPFN experiments.

这个 Dataset 把薪资预测原始表格整理成三类数据：
- `self.x`: 表格特征，包含类别特征的 ordinal 编码和数值特征。
- `self.text`: 用于生成文本 embedding 的职位描述文本。
- `self.y`: 经过 LabelEncoder 编码后的分类标签。
"""

import os
import torch
import numpy as np
import pandas as pd

import torch
from transformers import AutoTokenizer, AutoModel

from PIL import Image
from torch.utils.data import Dataset
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder

from pathlib import Path
from tqdm import tqdm
from mmpfn.models.dino_v2.models.vision_transformer import vit_base


class SalaryDataset(Dataset):
    """Load and preprocess the salary dataset."""

    def __init__(self, data_path):
        
        self.data_path = data_path
        
        FILENAME = 'train.csv'
        self.cat_features = ['location', 'company_name_encoded', 'job_type']
        num_features = ['experience_int']
        text_features = 'description'
        
        df = pd.read_csv(os.path.join(data_path, FILENAME))
        # 下面几步把原始招聘字段清洗成模型需要的统一格式。
        df = df.rename({"salary":"Y"}, axis=1) # rename label
        df['experience_int'] = df['experience'].str.split("-").str.get(0) # compute years of experience
        df.loc[df.job_description.isnull(),'job_description']= '' # replace NaN job_description with ''
        df.loc[df.job_desig.isnull(),'job_desig']= '' # replace NaN job_desig with ''
        df.loc[df.key_skills.isnull(),'key_skills']= '' # replace NaN key_skills with ''
        df[text_features] = df['job_description'] + ' ' + df['job_desig']+ ' ' + df['key_skills'] # concatenate text fields
        df = df[self.cat_features + num_features + [text_features, 'Y']] # drop unused columns
        df = df.dropna().reset_index(drop=True) # drop na
        df[self.cat_features] = df[self.cat_features].astype(str) # format
        df[num_features] = df[num_features].astype(int) # format 
        
        le = LabelEncoder()
        df['Y'] = le.fit_transform(df['Y']) # label encoding of target variable
        
        self.y = df['Y'].values
        self.text = df[[text_features]]
        df = df.drop(columns=['Y', text_features])

        # TabPFN/MMPFN 需要数值输入；类别列先用 OrdinalEncoder 转为整数编号。
        ordianl_encoder = OrdinalEncoder()
        self.x = ordianl_encoder.fit_transform(df[self.cat_features])
        self.x = pd.concat([pd.DataFrame(self.x, columns=self.cat_features), df[num_features]], axis=1).values
        
        
    def get_embeddings(self, save=True):
        """Load cached text embeddings or compute them with a transformer encoder."""
        
        path = f'embeddings/salary/salary.pt'

        if os.path.exists(path):
            print(f"Load embeddings from {path}")
            self.embeddings = torch.load(path)
        else:
            # 文本 embedding 只需计算一次，之后会保存到 embeddings/salary/salary.pt。
            local = False
            # model_name = "microsoft/deberta-v3-base" 
            # local_dir = ".dataset/deberta"
            model_name = "google/electra-base-discriminator"
            local_dir = "models/electra"
            if 'deberta' in model_name:
                use_fast = False
            else:
                use_fast = True
            
            if local:
                tokenizer = AutoTokenizer.from_pretrained(local_dir, use_fast=use_fast, local_files_only=True)
                text_encoder = AutoModel.from_pretrained(local_dir, local_files_only=True).cuda().eval()
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
                text_encoder = AutoModel.from_pretrained(model_name).cuda().eval()

            self.embeddings = []
            with torch.no_grad():
                for _, texts in tqdm(self.text.iterrows()):
                    last_hidden_states = []
                    for text in texts:
                        # 取 [CLS] token 的 hidden state 作为整段文本的向量表示。
                        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
                        inputs = {key: value.to('cuda') for key, value in inputs.items()}
                        outputs = text_encoder(**inputs)
                        last_hidden_state = outputs.last_hidden_state[:, 0, :].detach().cpu()
                        last_hidden_states.append(last_hidden_state)
                        del inputs, outputs, last_hidden_state
                        torch.cuda.empty_cache()
                    self.embeddings.append(last_hidden_states)

            self.embeddings = torch.stack([torch.stack(inner, dim=0) for inner in self.embeddings], dim=0).squeeze(-2)
            torch.save(self.embeddings, path)
        
        return self.embeddings
            

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        """Return one sample as (tabular_features, embedding, label)."""
        x = self.x[idx]
        image = self.embeddings[idx//self.batch_size] if hasattr(self, 'embeddings') else None
        y = self.y[idx]

        return x, image, y
