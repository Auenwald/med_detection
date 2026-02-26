import argparse
from transformers import SegformerForSemanticSegmentation
from busi_dataset import *
from torch.utils.data import Subset, DataLoader
import torch.nn.functional as F
import json
import os
import utils_busi as utils
import random
import numpy as np
import torch
import crossattention_segformer_cosine_sim as crossattention_segformer

from losses import soft_dice_loss


def _bin_metrics_from_confmat(confmat: torch.Tensor, eps: float = 1e-6):
    """
    Erwartet binäre Konfusionsmatrix [2,2] mit rows=GT, cols=Pred.
    Gibt Dict mit dice, iou, recall, precision, specificity zurück.
    """
    if confmat.numel() != 4:
        raise ValueError("Diese Helper-Funktion ist für num_classes=2 gedacht.")

    tp = confmat[1, 1].float()
    fp = confmat[0, 1].float()
    fn = confmat[1, 0].float()
    tn = confmat[0, 0].float()

    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    iou  = tp / (tp + fp + fn + eps)               # IoU der Tumor-Klasse
    recall = tp / (tp + fn + eps)                   # Sensitivity
    precision = tp / (tp + fp + eps)                # PPV
    specificity = tn / (tn + fp + eps)

    return {
        "dice": float(dice.item()),
        "iou_tumor": float(iou.item()),
        "recall": float(recall.item()),
        "precision": float(precision.item()),
        "specificity": float(specificity.item()),
    }

@torch.no_grad()
def _update_confmat(confmat: torch.Tensor, pred: torch.Tensor, target: torch.Tensor,
                    num_classes: int, ignore_index: int | None = None):
    """
    confmat: (C,C) on CPU
    pred, target: (B,H,W) on any device, int64 class indices
    """
    if ignore_index is not None:
        mask = target != ignore_index
        pred = pred[mask]
        target = target[mask]

    # flatten
    pred = pred.view(-1).to(torch.int64).cpu()
    target = target.view(-1).to(torch.int64).cpu()

    k = num_classes
    idx = target * k + pred
    hist = torch.bincount(idx, minlength=k*k).view(k, k)
    confmat += hist
    return confmat

def _miou_from_confmat(confmat: torch.Tensor, eps: float = 1e-6):
    """
    Returns:
      miou_float, per_class_dict {class_idx: iou_float}
    """
    tp = torch.diag(confmat).to(torch.float32)
    fp = confmat.sum(0).to(torch.float32) - tp
    fn = confmat.sum(1).to(torch.float32) - tp
    denom = tp + fp + fn + eps
    iou = tp / denom  # (C,)
    # nur Klassen mitteln, die vorkommen (Zeile oder Spalte > 0)
    valid = (confmat.sum(1) > 0) | (confmat.sum(0) > 0)
    if valid.any():
        miou = iou[valid].mean().item()
    else:
        miou = 0.0
    per_class = {int(i): float(iou[i].item()) for i in range(len(iou))}
    return miou, per_class


def build_segformer(num_labels=2, in_channels=1, checkpoint="nvidia/mit-b5"):
    model = SegformerForSemanticSegmentation.from_pretrained(
        checkpoint,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )
    # alter input dim to 1
    old = model.segformer.encoder.patch_embeddings[0].proj
    new = torch.nn.Conv2d(
        in_channels=in_channels,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=(old.bias is not None),
    )
    with torch.no_grad():
        # Mittel über RGB-Gewichte als Start
        if old.in_channels == 3 and in_channels == 1:
            new.weight[:] = old.weight.mean(dim=1, keepdim=True)
            if old.bias is not None:
                new.bias[:] = old.bias
        else:
            torch.nn.init.kaiming_normal_(new.weight, nonlinearity="relu")
            if new.bias is not None:
                torch.nn.init.zeros_(new.bias)
    model.segformer.encoder.patch_embeddings[0].proj = new
    return model



def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def main():

    parser = argparse.ArgumentParser(description="Train SegFormer on BreastDM")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--gpu", type=int, default=1, help="chosen gpu")
    parser.add_argument("--mode", type=str, default="edge", help="Hybrid mode: edge, fft, dct, fft_dct, fft_dct_edge")
    parser.add_argument("--log_path", type=str, default="./logs/log.json", help="specify log path")
    parser.add_argument("--seed", type=int, default=0, help="Seed")
    parser.add_argument("--split", type=int, default=100, help="Split")
    parser.add_argument("--samples", type=int, default=100, help="number of samples")

    parser.add_argument("--loss_coef", type=float, default=0.01, help="lambda for cosine sim")
    
    parser.add_argument("--ckpt_path", type=str, default="./checkpoints/default_best_ckp.pt")
    parser.add_argument("--select_metric", type=str, default="dice", choices=["dice", "iou_tumor", "mean_iou"])


    args = parser.parse_args()

    LR = args.lr
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    GPU = args.gpu
    device = f'cuda:{GPU}' if torch.cuda.is_available() else "cpu"
    MODE = args.mode
    LOG_PATH = args.log_path  
    SEED = args.seed
    SPLIT = max(1, min(100, args.split)) 
    SAMPLES = args.samples
    LAMBDA = args.loss_coef


    set_seed(SEED)
    rng = np.random.default_rng(SEED)

   # 1) Split-Indizes einmal bestimmen (ohne Transforms; nur len() nötig)
    full_for_split = BUSIDataset('./busi', transform=None)
    n_total = len(full_for_split)

    rng_split = np.random.default_rng(42)   # fix -> immer gleicher Split
    all_indices = np.arange(n_total)
    rng_split.shuffle(all_indices)

    train_ratio, val_ratio = 0.7, 0.15
    n_train = int(train_ratio * n_total)
    n_val   = int(val_ratio * n_total)

    train_idx = all_indices[:n_train]
    val_idx   = all_indices[n_train:n_train+n_val]
    test_idx  = all_indices[n_train+n_val:]

    # 2) Drei Dataset-Instanzen mit passenden Transforms
    train_dataset = BUSIDataset('./busi', transform=utils.get_train_transforms())
    val_dataset   = BUSIDataset('./busi', transform=utils.get_val_transforms())
    test_dataset  = BUSIDataset('./busi', transform=utils.get_val_transforms())

    # 3) Subsets bauen (Indices sind identisch, nur Transforms unterscheiden sich)
    train_subset = Subset(train_dataset, train_idx)
    val_subset   = Subset(val_dataset,   val_idx)
    test_subset  = Subset(test_dataset,  test_idx)

    # 4) Optional: Sparse-Training aus Trainingssplit ziehen
    n_sparse = min(len(train_idx), max(1, SAMPLES))
    rng_sparse = np.random.default_rng(SEED)        # abhängig von --seed
    sparse_idx = rng_sparse.choice(train_idx, size=n_sparse, replace=False)

    train_sparse_subset = Subset(train_dataset, sparse_idx)

    # 5) DataLoader
    dataloader_train = DataLoader(train_sparse_subset, batch_size=BATCH_SIZE, shuffle=True)
    dataloader_val   = DataLoader(val_subset, batch_size=BATCH_SIZE*2, shuffle=False)
    dataloader_test  = DataLoader(test_subset, batch_size=BATCH_SIZE*2, shuffle=False)
     

    model = crossattention_segformer.build_segformer_hybrid(checkpoint='nvidia/mit-b5', mode=MODE).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)


    print("Start training…")


    best_score = -float("inf")

    for epoch in range(1, EPOCHS + 1):
        train(model, dataloader_train, optim, device, LAMBDA)

        miou, per_class, metrics = validate(
            val_loader=dataloader_val,
            model=model,
            DEVICE=device,
            LOG_PATH=LOG_PATH,
            dataset_name="BreastDM",
            epoch=epoch,
            max_epochs=EPOCHS,
            num_classes=2,
            ignore_index=None,
            log_every=50
        )

        # fetching metric
        key = args.select_metric
        current = metrics.get(key, miou) 

        if current > best_score:
            best_score = current
            os.makedirs(os.path.dirname(args.ckpt_path), exist_ok=True)
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optim.state_dict(),
                "score": best_score,
                "metric_key": key,
                "metrics": metrics,
                "args": vars(args),
            }, args.ckpt_path)
            print(f"[checkpoint] New best {key}={best_score:.4f} @ epoch {epoch} -> {args.ckpt_path}", flush=True)
        



    print("Evaluating best checkpoint on TEST…")
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    miou_test, per_class_test, metrics_test = validate(
        val_loader=dataloader_test,
        model=model,
        DEVICE=device,
        LOG_PATH=LOG_PATH,            # wird unter demselben JSON ergänzt
        dataset_name="BreastDM_test", # eigener Key für Test
        epoch=ckpt.get("epoch", -1),  # Info, aus welchem Epoch der Best-CKPT stammt
        max_epochs=EPOCHS,
        num_classes=2,
        ignore_index=None,
        log_every=50
    )

    print(f"[TEST] mean-IoU: {miou_test*100:.2f}%  "
        f"Dice: {metrics_test.get('dice', 0)*100:.2f}%  "
        f"IoU(Tumor): {metrics_test.get('iou_tumor', 0)*100:.2f}%", flush=True)
    


     # --- remove checkpoint
    ckpt_path = args.ckpt_path
    if os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
            print(f"Deleted checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"Could not delete checkpoint {ckpt_path}: {e}")
    
def train(model, dataloader, optim, device, LAMBDA, log_interval=50):
    model.train()
    ce = torch.nn.CrossEntropyLoss()
    running_loss, running_acc, n_batches = 0.0, 0.0, 0

    total_batches = len(dataloader)

    for b, (x, y) in enumerate(dataloader, start=1):

        x = x.to(device)
        y = y.to(device, dtype=torch.long)

        if y.dim() == 4 and y.size(1) == 1:
            y = y.squeeze(1) 

        optim.zero_grad(set_to_none=True)
        logits, align = model(x, return_align=True)
        
        logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)


        loss_ce = ce(logits, y)
        dice_loss = soft_dice_loss(logits, y, ignore_index=None) 
        loss = loss_ce + 0.5 * dice_loss + LAMBDA * align
        loss.backward()
        optim.step()

        # pixel accuracy 
        with torch.no_grad():
            pred = logits.argmax(1)
            acc = (pred == y).float().mean()

        running_loss += loss.item()
        running_acc += acc.item()
        
        if (b % log_interval == 0 or b == total_batches):
            avg_loss = running_loss / b
            avg_acc  = running_acc / b
            print(f"[batch {b:5d}/{total_batches}] "
                  f"loss={loss.item():.4f}  avg_loss={avg_loss:.4f}  "
                  f"acc={acc:.4f}  avg_acc={avg_acc:.4f}",
                  flush=True)

        # Debugging
        # if b > 50:
        #     break

    return {
        "loss": running_loss / total_batches,
        "acc":  running_acc  / total_batches
    }
        


@torch.no_grad()
def validate(val_loader,
             model,
             DEVICE,
             LOG_PATH: str | None,
             dataset_name: str,
             epoch: int,
             max_epochs: int,
             num_classes: int,
             ignore_index: int | None = None,
             log_every: int = 10):
    model.eval()
    total_batches = len(val_loader)

    # push it to CPU
    confusion_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64, device="cpu")

    for idx, (data, targets) in enumerate(val_loader, start=1):
        if data is None or targets is None:
            continue

        # remove channel dimension
        if targets.dim() == 4 and targets.size(1) == 1:
            targets = targets.squeeze(1)


        targets = targets.to(DEVICE, dtype=torch.long, non_blocking=True)

        data = data.to(DEVICE, non_blocking=True)

        # forward path and upsampling
        logits = model(pixel_values=data)
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)

        preds = torch.argmax(logits, dim=1)  # [B,H,W]

        # update confusion matrix
        confusion_matrix = _update_confmat(confusion_matrix, preds, targets, num_classes, ignore_index)

        if (idx % log_every) == 0 or idx == total_batches:
            print(f'[val-{dataset_name}] Epoch {epoch}/{max_epochs} '
                  f'Progress: {idx}/{total_batches}', flush=True)

        # Debugging...
        # if idx > 10:
        #     break

    # mIoU gesamt + per-class
    miou, per_class_miou = _miou_from_confmat(confusion_matrix)

    # metrics...
    extra_metrics = {}
    if num_classes == 2 and ignore_index is None:
        extra_metrics = _bin_metrics_from_confmat(confusion_matrix)

    # terminal-logging
    msg = (f'[val-{dataset_name}] Epoch {epoch}/{max_epochs} '
           f'mean-IoU: {miou*100:.2f}')
    if extra_metrics:
        msg += (f' | Dice: {extra_metrics["dice"]*100:.2f}'
                f'  IoU(T): {extra_metrics["iou_tumor"]*100:.2f}'
                f'  Recall: {extra_metrics["recall"]*100:.2f}'
                f'  Prec: {extra_metrics["precision"]*100:.2f}'
                f'  Spec: {extra_metrics["specificity"]*100:.2f}')
    print(msg, flush=True)

    # json-logging
    if LOG_PATH:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        scores = {}
        if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > 0:
            try:
                with open(LOG_PATH, 'r') as f:
                    scores = json.load(f)
            except json.JSONDecodeError:
                print(f"Warnung: {LOG_PATH} ist leer oder ungültig. Starte mit leerem Dict.")

        dataset_key = dataset_name
        if dataset_key not in scores:
            scores[dataset_key] = {}

        entry = {
            "mean_iou": round(miou * 100.0, 3),
            "per_class_iou": {str(k): round(v * 100.0, 3) for k, v in per_class_miou.items()}
        }
        if extra_metrics:
            entry.update({k: round(v * 100.0, 3) for k, v in extra_metrics.items()})

        scores[dataset_key][str(epoch)] = entry

        with open(LOG_PATH, 'w') as f:
            json.dump(scores, f, indent=4)


    # am Ende von validate()
    metrics = {
        "mean_iou": miou,
        "per_class_iou": per_class_miou,
    }
    if num_classes == 2 and ignore_index is None:
        metrics.update({
            "dice": extra_metrics["dice"],
            "iou_tumor": extra_metrics["iou_tumor"],
            "recall": extra_metrics["recall"],
            "precision": extra_metrics["precision"],
            "specificity": extra_metrics["specificity"],
        })

    return miou, per_class_miou, metrics




if __name__ == "__main__":
    main()