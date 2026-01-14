import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


from pathlib import Path
from collections import defaultdict
import numpy as np


def get_train_transforms():
    # return A.Compose([
    #     A.Resize(512, 512),
    #     A.Affine(
    #         scale=(0.98, 1.02),
    #         translate_percent=(0.0, 0.02),
    #         rotate=(-5, 5),
    #         p=0.5
    #     ),
    #     A.GaussianBlur(blur_limit=(3, 3), p=0.1),
    #     A.GaussNoise(std_range=(0.01, 0.03), mean_range=(0.0, 0.0), per_channel=False, p=0.2),
    #     A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.2),
    #     A.Normalize(mean=(0.5,), std=(0.25,)),
    #     ToTensorV2(transpose_mask=True),
    # ])

    return A.Compose([
        A.Resize(512, 512),
        A.Affine(
            scale=(0.98, 1.02),
            translate_percent=(0.0, 0.02),
            rotate=(-5, 5),
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            p=0.5
        ),
        A.GaussianBlur(blur_limit=(3, 3), p=0.1),
        A.GaussNoise(std_range=(0.01, 0.03), mean_range=(0.0, 0.0), per_channel=False, p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.2),
        A.Normalize(mean=(0.5,), std=(0.25,)),
        ToTensorV2(transpose_mask=True),
    ])





def get_val_transforms():
    return A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.5,), std=(0.25,)),
        ToTensorV2(transpose_mask=True),
    ])


