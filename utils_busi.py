import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


from pathlib import Path
from collections import defaultdict
import numpy as np


def get_train_transforms():
    # return A.Compose([
    #     A.Affine(
    #         scale=(0.97, 1.03),
    #         translate_percent=(0.0, 0.03),
    #         rotate=(-7, 7),
    #         shear=0.0,
    #         interpolation=cv2.INTER_LINEAR,
    #         mask_interpolation=cv2.INTER_NEAREST,
    #         border_mode=cv2.BORDER_REFLECT_101,
    #         fill=0,          # Bildfüllung bei BORDER_CONSTANT
    #         fill_mask=0,     # Maskenfüllung
    #         p=0.5,
    #     ),
    #     A.HorizontalFlip(p=0.3),
    #     A.ElasticTransform(
    #         alpha=10,
    #         sigma=6,
    #         interpolation=cv2.INTER_LINEAR,
    #         mask_interpolation=cv2.INTER_NEAREST,
    #         border_mode=cv2.BORDER_REFLECT_101,
    #         fill=0,
    #         fill_mask=0,
    #         approximate=False,
    #         same_dxdy=True,
    #         p=0.15,
    #     ),
    #     A.GaussianBlur(blur_limit=(3, 5), p=0.15),
    #     A.GaussNoise(
    #         std_range=(0.02, 0.06),   # ~ 5–15/255 bei uint8
    #         mean_range=(0.0, 0.0),
    #         per_channel=False,
    #         noise_scale_factor=1.0,
    #         p=0.25,
    #     ),
    #     A.RandomGamma(gamma_limit=(90, 110), p=0.25),
    #     A.RandomBrightnessContrast(brightness_limit=0.08, contrast_limit=0.08, p=0.25),
    #     A.CLAHE(clip_limit=(1.5, 2.0), tile_grid_size=(8, 8), p=0.15),
    #     A.Normalize(mean=(0.5,), std=(0.25,)),
    #     ToTensorV2(transpose_mask=True),
    # ])


    return A.Compose([
        A.Resize(512, 512),
        A.Affine(
            scale=(0.98, 1.02),
            translate_percent=(0.0, 0.02),
            rotate=(-5, 5),
            p=0.5
        ),
        A.GaussianBlur(blur_limit=(3, 3), p=0.1),
        A.GaussNoise(std_range=(0.01, 0.03), mean_range=(0.0, 0.0), per_channel=False, p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.2),
        A.Normalize(mean=(0.5,), std=(0.25,)),
        ToTensorV2(transpose_mask=True),
    ])





def get_val_transforms():
    A.Resize(512, 512),
    return A.Compose([
        A.Normalize(mean=(0.5,), std=(0.25,)),
        ToTensorV2(transpose_mask=True),
    ])


