import torch



def soft_dice_loss(logits: torch.Tensor,
                   target: torch.Tensor,
                   eps: float = 1e-6,
                   ignore_index: int | None = None) -> torch.Tensor:
    """
    Binary Soft-Dice-Loss für num_classes=2 (Hintergrund/Tumor).
    logits: [B,2,H,W] (raw logits)
    target: [B,H,W]   (0/1)
    """
    if logits.size(1) != 2:
        raise ValueError("soft_dice_loss erwartet 2 Klassen (C=2).")

    probs = torch.softmax(logits, dim=1)[:, 1]  # Tumor-Wahrscheinlichkeit: [B,H,W]
    target = target.float()

    if ignore_index is not None:
        mask = (target != float(ignore_index))
        probs = probs[mask]
        target = target[mask]

    # flatten
    probs = probs.reshape(-1)
    target = target.reshape(-1)

    intersection = (probs * target).sum()
    denom = probs.sum() + target.sum()

    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice