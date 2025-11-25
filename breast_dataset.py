import torch 
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import cv2
import numpy as np


import random

# import albumentations as A


def get_patient_id(p: Path, anchor="images"):
    parts = p.parts
    if anchor in parts:
        i = parts.index(anchor)
        return parts[i + 1]  # nächstes Segment nach "images"
    raise ValueError(f'"{anchor}" nicht im Pfad enthalten: {p}')



class BreastDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        
        self.root = Path(root_dir)
        self.split = split
        self.transform = transform

        img_dir = self.root / split / "images/"
        # mask_dir = self.root / split / "labels/"

        self.images = sorted(img_dir.rglob('*.jpg'))

            


        # self.masks = sorted(mask_dir.rglob('*.png'))


        # if len(self.images) != len(self.masks):
        #     print(f"[WARN] {len(self.images)} images, {len(self.masks)} masks – pairing by index")

        print(len(self.images))



    def __getitem__(self, index):

        img_path = self.images[index]

        mask_path = Path(str(img_path).replace("images", "labels").replace(".jpg", ".png"))

        img = np.array(Image.open(img_path).convert("L"))  
        mask = np.array(Image.open(mask_path).convert("L")) 
        mask = (mask > 0).astype(np.uint8)    
          

        # --- transformation via albumentation
        if self.transform is not None:

            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"]

        else:
            # --- Standardkonvertierung zu Torch ---
            img = torch.from_numpy(img).unsqueeze(0).float() / 255.0  # (1,H,W)
            mask = torch.from_numpy(mask).unsqueeze(0).float()          # (1,H,W)

        return img, mask


    def __len__(self):
        return len(self.images)