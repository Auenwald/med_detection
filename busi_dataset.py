import torch 
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import cv2
import numpy as np


import random


class BUSIDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform


        img_dir = self.root_dir / "Dataset_BUSI_with_GT/images/"

        self.images = sorted(img_dir.rglob('*.png'))
        

    def __getitem__(self, index):

        img_path = self.images[index]
        mask_path = Path(str(img_path).replace("images", "masks"). replace(".png", "_mask.png"))



        img = np.array(Image.open(img_path).convert("L"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 0).astype(np.uint8)

        if self.transform:

            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask']

        else:
            # --- Standardkonvertierung zu Torch ---
            img = torch.from_numpy(img).unsqueeze(0).float() / 255.0  # (1,H,W)
            mask = torch.from_numpy(mask).unsqueeze(0).float()          # (1,H,W)  

        
        return img, mask

    
    def __len__(self):
        return len(self.images)
