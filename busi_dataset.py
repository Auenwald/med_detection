import torch
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class BUSIDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        img_dir = self.root_dir / "Dataset_BUSI_with_GT/images/"
        self.images = sorted(img_dir.rglob("*.png"))

    def _load_union_mask(self, img_path: Path, img_shape):
        # masks/ Ordner passend zum images/ Ordner
        mask_dir = Path(str(img_path.parent).replace("images", "masks"))
        stem = img_path.stem  # Dateiname ohne .png

        mask_paths = sorted(mask_dir.glob(stem + "_mask*.png"))
        if len(mask_paths) == 0:
            raise FileNotFoundError(f"No mask found for image: {img_path}")

        union = np.zeros(img_shape, dtype=np.uint8)
        for mp in mask_paths:
            m = np.array(Image.open(mp).convert("L"))
            m = (m > 0).astype(np.uint8)
            # safety: falls Größen minimal abweichen, lieber hart failen statt silently kaputt
            if m.shape != union.shape:
                raise ValueError(
                    f"Mask shape {m.shape} != image shape {union.shape} for {img_path.name} ({mp.name})"
                )
            union = np.maximum(union, m)

        return union

    def __getitem__(self, index):
        img_path = self.images[index]

        img = np.array(Image.open(img_path).convert("L"))
        mask = self._load_union_mask(img_path, img.shape)

        if self.transform:
            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"]
        else:
            img = torch.from_numpy(img).unsqueeze(0).float() / 255.0  # (1,H,W)
            mask = torch.from_numpy(mask).unsqueeze(0).float()        # (1,H,W)

        return img, mask

    def __len__(self):
        return len(self.images)
