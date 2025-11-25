from breast_dataset import *

from torch.utils.data import DataLoader
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt


split = 'train'
root_dir = './seg'


# img_dir = Path(root_dir) / split / "images"
# paths = sorted(img_dir.rglob("*.jpg"))

# print("Total JPGs:", len(paths))
# print("Beispiele:")
# for p in paths[:8]: print(" ", p)

# # Zähle pro Phase-Ordner (Sub1, VIBRANT, VIBRANT+C1, …)
# phases = [p.parent.name for p in paths]
# print("Top-Phasen:", Counter(phases).most_common(10))

# # Zähle pro Patient (angenommen: .../<Patient>/<Phase>/<file>.jpg)
# patients = [p.parents[1].name for p in paths]  # ggf. anpassen!
# print("Anzahl Patienten:", len(set(patients)))
# print("Top-Patienten:", Counter(patients).most_common(5))



breast_dataset = BreastDataset('./seg', 'train')


train_dataloader = DataLoader(breast_dataset, batch_size=1, shuffle=True)


x, y = next(iter(train_dataloader))

# Tensor -> NumPy (Batch- & Kanal-Dimension entfernen)
x_np = x[0].cpu().numpy().squeeze()  # (H,W)
y_np = y[0].cpu().numpy().squeeze()  # (H,W)

# Maske binär darstellen
y_np = (y_np > 0.5).astype(np.uint8)

# Plotten
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(x_np, cmap="gray")
plt.title("Image")
plt.axis("off")
plt.savefig("figure.png")

plt.subplot(1, 3, 2)
plt.imshow(y_np, cmap="gray")
plt.title("Mask")
plt.axis("off")
plt.savefig("mask.png")

plt.subplot(1, 3, 3)
plt.imshow(x_np, cmap="gray")
plt.imshow(y_np, cmap="Reds", alpha=0.35)
plt.title("Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()





