import json
import numpy as np

def summarize_log_metrics(log_path: str, dataset_key: str = "BreastDM", info=""):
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

    print(f"\n Summary for '{dataset_key}' {info} ({len(data)} epochs):")
    for k, v in summary.items():
        print(f"{k:15s}  mean={v['mean']:.3f}   std={v['std']:.3f}   max={v['max']:.3f}")

    return summary

baseline_summary = summarize_log_metrics("./logs/baseline_seed0_split1.json", dataset_key="BreastDM", info="Baseline")
baseline_summary = summarize_log_metrics("./logs/baseline_seed1_split1.json", dataset_key="BreastDM", info="Baseline")
baseline_summary = summarize_log_metrics("./logs/baseline_seed2_split1.json", dataset_key="BreastDM", info="Baseline")


cross_summary    = summarize_log_metrics("./logs/edge_seed0_split1.json", dataset_key="BreastDM", info="Image + Edge")
cross_summary    = summarize_log_metrics("./logs/edge_seed1_split1.json", dataset_key="BreastDM", info="Image + Edge")
cross_summary    = summarize_log_metrics("./logs/edge_seed2_split1.json", dataset_key="BreastDM", info="Image + Edge")
