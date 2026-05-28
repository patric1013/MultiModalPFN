"""PAD-UFES-20 skin lesion dataset adapter for MMPFN experiments.

这个数据集同时包含病人/病灶表格信息和皮肤病灶图片。
处理后：
- `self.x`: 病人背景、症状等表格特征。
- `self.images`: resize 后的 RGB 图像张量。
- `self.embeddings`: DINOv2 提取的图像向量。
- `self.y`: diagnostic 标签编码。
"""

import os
import torch
import numpy as np
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder

from pathlib import Path

from mmpfn.models.dino_v2.models.vision_transformer import vit_base

from transformers import AutoModel


class PADUFES20Dataset(Dataset):
    """Load PAD-UFES-20 metadata and image embeddings."""

    def __init__(self, data_path):
        
        self.data_path = data_path
        
        self.df = pd.read_csv(os.path.join(data_path, "metadata.csv"))
        
        # Define categorical column names explicitly
        self.bool_cats = ['smoke', 'drink', 'pesticide', 'skin_cancer_history', 'cancer_history','has_piped_water', 'has_sewage_system', 'itch', 'grew', 'hurt','bleed', 'elevation', 'biopsed', 'changed']
        self.string_cats = ['background_father', 'background_mother', 'gender', 'region']
        self.num_features = ['age', 'diameter_1', 'diameter_2']
        self.image_features = ['img_id']
        self.target_col = 'diagnostic'
        # self.drop_cols = ['patient_id', 'lesion_id', 'img_id']
        self.cat_features = self.bool_cats + self.string_cats

        # bool/string 类别列都先编码为整数，再和数值列拼接。
        self.encoder = OrdinalEncoder()
        self.x = self.encoder.fit_transform(self.df[self.cat_features])
        self.x = pd.concat([pd.DataFrame(self.x, columns=self.cat_features), self.df[self.num_features]], axis=1).values
        
        self.target_encoder = LabelEncoder()
        self.y = self.target_encoder.fit_transform(self.df[self.target_col])


    def get_images(self, img_size=14*24): # image size must be a multiple of 14
        """Read lesion images and convert them to normalized torch tensors.

        DINOv2 的 patch size 是 14，所以图像边长最好是 14 的倍数。
        返回形状是 (B, N, C, H, W)：B 是样本数，N 是每个样本的图片数。
        """
        
        self.images = []
        
        for _, paths in self.df[self.image_features].iterrows():
            image_set = []
            for path in paths:
                image_path = os.path.join(self.data_path, 'imgs', path)
                if not os.path.exists(image_path):
                    print(f"Image {image_path} does not exist, skipping.")
                    continue
                # image_path = os.path.join(image_path, os.listdir(image_path)[0])
                with Image.open(image_path) as img:
                    img = img.convert("RGB")
                    img = np.array(img.resize((img_size, img_size), Image.BILINEAR), dtype=np.float32) 
                    image_set.append(img)
            self.images.append(image_set)
        
        self.images = np.stack(self.images, axis=0)  # (B, N, H, W, C)
        self.images = torch.from_numpy(np.transpose(self.images, (0,1,4,2,3))).float() # (B, N, C, H, W)
        self.images /= 255.0
        
        return self.images
        
        
    def get_embeddings(self, batch_size=16):
        """Load cached DINO embeddings or compute them from `self.images`."""
        
        model_name = 'dinov2'
        # model_name = 'dinov3'
        path = f'embeddings/pad_ufes_20/pad_ufes_20_{model_name}.pt'

        if os.path.exists(path):
            print(f"Load embeddings from {path}")
            self.embeddings = torch.load(path)
        else:
            local = True
            if local:
                image_encoder = vit_base(patch_size=14, img_size=518, init_values=1.0, num_register_tokens=0, block_chunks=0)
                image_model_path = f"{Path().absolute()}/parameters/dinov2_vitb14_pretrain.pth"
                image_state_dict = torch.load(image_model_path)
                image_encoder.load_state_dict(image_state_dict)
                _ = image_encoder.cuda().eval()
            else:
                MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
                image_encoder = AutoModel.from_pretrained(MODEL_ID).cuda().eval()

            self.embeddings = []
            
            with torch.no_grad():
                all_embeddings = []
                for i in range(0, self.images.shape[0], batch_size):
                    # 原始形状 [B, N, C, H, W]，先展平成 [B*N, C, H, W] 送入图像编码器。
                    batch = self.images[i:i+batch_size].to("cuda", non_blocking=True) # Grab a batch of shape [B, N, H, W, C]
                    batch = batch.view(-1, *batch.shape[2:])  
                    
                    feats = image_encoder.forward_features(batch)
                    embs = feats['x_norm_clstoken']
                    
                    # feats = image_encoder(batch)
                    # embs = feats['last_hidden_state'][:,0,:]
                    
                    embs = embs.view(-1, self.images.shape[1], embs.shape[-1])  # Reshape back to [B, N, 768]
                    all_embeddings.append(embs.cpu())
                self.embeddings = torch.cat(all_embeddings, dim=0)  # [total_size, N, 768]
            
            torch.save(self.embeddings, path)    
        
        return self.embeddings
            

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """Return one sample as (tabular_features, image_embedding, label)."""
        x = self.x[idx]
        image = self.embeddings[idx] if hasattr(self, 'embeddings') else None
        y = self.y[idx]

        return x, image, y
