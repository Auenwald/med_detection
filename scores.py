import json
import numpy as np

def summarize_log_metrics(log_path: str, dataset_key: str = "BreastDM", info="", print_results=True):
    """
    Liest ein Logfile im JSON-Format (wie dein 'log.json') und berechnet
    Mittelwert, Maximum und Standardabweichung über alle Epochen
    für jede Metrik im angegebenen Dataset.

    Args:
        log_path (str): Pfad zur Log-Datei.
        dataset_key (str): z. B. "BreastDM" (Top-Level-Key im JSON).

    Returns:
        dict: {metric_name: {"mean": ..., "std": ..., "max": ...}}
    """
    with open(log_path, "r") as f:
        logs = json.load(f)

    if dataset_key not in logs:
        raise KeyError(f"Dataset '{dataset_key}' nicht im Log gefunden. "
                       f"Vorhanden: {list(logs.keys())}")

    data = logs[dataset_key]
    metrics = {}

    # alle epoch values durchgehen
    for epoch_str, values in data.items():
        for k, v in values.items():
            # nur numerische Metriken berücksichtigen (z. B. mean_iou, dice, recall, etc.)
            if isinstance(v, (int, float)):
                metrics.setdefault(k, []).append(v)

    # calculating
    summary = {}
    for k, vals in metrics.items():
        arr = np.array(vals, dtype=np.float32)
        summary[k] = {
            "mean": float(arr.mean()),
            "std":  float(arr.std()),
            "max":  float(arr.max()),
        }

    
    if print_results:
        print(f"\n Summary for '{dataset_key}' {info} ({len(data)} epochs):")
        for k, v in summary.items():
            print(f"{k:15s}  mean={v['mean']:.3f}   std={v['std']:.3f}   max={v['max']:.3f}")

    return summary





def show_results(samples, seeds, modality=None, row_name="Base line"):
    pass


samples = [100, 200, 400]
seeds = [0, 1, 2]


# edge

for sample in samples:

    dice_total = []
    iou_tumor_total = []
    for seed in seeds:
        baseline_summary = summarize_log_metrics(f"./logs_cnn/edge_seed{seed}_samples{sample}_segformer_cnn.json", dataset_key="BreastDM_test", info=f"Baseline {sample} Samples", print_results=False)
        dice_total.append(baseline_summary['dice']['mean'])
        iou_tumor_total.append(baseline_summary['iou_tumor']['mean'])
        

    dice = np.round(np.mean(np.array(dice_total)), 2)
    iou_tumor = np.round(np.mean(np.array(iou_tumor_total)), 2)

    dice_std = np.round(np.std(np.array(dice_total)), 2)
    iou_tumor_std = np.round(np.std(np.array(iou_tumor_total)), 2)


    print(f'Image+Edge, Samples {sample} ### Dice: {dice} +- {dice_std}, IoU Tumor: {iou_tumor} +- {iou_tumor_std}')


# dct 
for sample in samples:

    dice_total = []
    iou_tumor_total = []
    for seed in seeds:
        baseline_summary = summarize_log_metrics(f"./logs_cnn/dct_seed{seed}_samples{sample}_segformer_cnn.json", dataset_key="BreastDM_test", info=f"Baseline {sample} Samples", print_results=False)
        dice_total.append(baseline_summary['dice']['mean'])
        iou_tumor_total.append(baseline_summary['iou_tumor']['mean'])
        

    dice = np.round(np.mean(np.array(dice_total)), 2)
    iou_tumor = np.round(np.mean(np.array(iou_tumor_total)), 2)

    dice_std = np.round(np.std(np.array(dice_total)), 2)
    iou_tumor_std = np.round(np.std(np.array(iou_tumor_total)), 2)


    print(f'Image+DCT, Samples {sample} ### Dice: {dice} +- {dice_std}, IoU Tumor: {iou_tumor} +- {iou_tumor_std}')

# fft 
for sample in samples:

    dice_total = []
    iou_tumor_total = []
    for seed in seeds:
        baseline_summary = summarize_log_metrics(f"./logs_cnn/fft_seed{seed}_samples{sample}_segformer_cnn.json", dataset_key="BreastDM_test", info=f"Baseline {sample} Samples", print_results=False)
        dice_total.append(baseline_summary['dice']['mean'])
        iou_tumor_total.append(baseline_summary['iou_tumor']['mean'])
        

    dice = np.round(np.mean(np.array(dice_total)), 2)
    iou_tumor = np.round(np.mean(np.array(iou_tumor_total)), 2)

    dice_std = np.round(np.std(np.array(dice_total)), 2)
    iou_tumor_std = np.round(np.std(np.array(iou_tumor_total)), 2)


    print(f'Image+FFT, Samples {sample} ### Dice: {dice} +- {dice_std}, IoU Tumor: {iou_tumor} +- {iou_tumor_std}')






