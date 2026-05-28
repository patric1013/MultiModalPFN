"""Women clothing review dataset adapter for MMPFN experiments.

这里把电商评论数据转换成：
- `self.x`: 类别特征和数值特征组成的表格矩阵。
- `self.text`: 标题和评论正文拼接后的文本。
- `self.y`: 评分标签，原始 1-5 分转成 0-4 类别。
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


class ClothDataset(Dataset):
    """Load and preprocess the clothing review dataset."""

    def __init__(self, data_path):
        
        self.data_path = data_path
        
        FILENAME = 'Womens Clothing E-Commerce Reviews.csv'
        self.cat_features = ['Division Name', 'Department Name', 'Class Name']
        num_features = ['Age', 'Positive Feedback Count']
        text_features = 'Review'
            
        df = pd.read_csv(os.path.join(data_path, FILENAME))
        
        df["rating"] = df["Rating"].copy() # rename label
        df = df.rename({"Rating":"Y"}, axis=1) 
        # 分类标签从 0 开始更方便 CrossEntropyLoss 使用。
        df['Y'] = df['Y'] - 1 # starts from 0
        df.loc[df.Title.isnull(),'Title'] = '' # replace NaN title with ''
        df.loc[df['Review Text'].isnull(),'Title'] = '' # drop NaN reviews (as title is too short)
        df[text_features] = df['Title'] + ' ' + df['Review Text'] # concatenate title and review text
        df = df.dropna().reset_index() # drop na
        df = df[self.cat_features + num_features + [text_features, 'Y']] # drop unused columns
        
        self.y = df['Y'].values
        self.text = df[[text_features]]
        df = df.drop(columns=['Y', text_features])

        # 类别列使用 ordinal 编码，和数值列一起作为表格输入。
        ordianl_encoder = OrdinalEncoder()
        self.x = ordianl_encoder.fit_transform(df[self.cat_features])
        self.x = pd.concat([pd.DataFrame(self.x, columns=self.cat_features), df[num_features]], axis=1).values
        
        
        
    def get_embeddings(self, save=True):
        """Load cached review embeddings or compute them with ELECTRA."""
        
        path = f'embeddings/cloth/cloth.pt'

        if os.path.exists(path):
            print(f"Load embeddings from {path}")
            self.embeddings = torch.load(path)
        else:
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
                        # 统一截断到 512 tokens，避免超长评论导致显存爆掉。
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
        """Return one sample as (tabular_features, text_embedding, label)."""
        x = self.x[idx]
        image = self.embeddings[idx//self.batch_size] if hasattr(self, 'embeddings') else None
        y = self.y[idx]

        return x, image, y
