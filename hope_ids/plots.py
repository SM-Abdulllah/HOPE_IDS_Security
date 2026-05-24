from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def make_basic_plots(out_dir: Path) -> dict[str, str]:
    """
    Generate small publication-draft diagnostic figures when matplotlib is available.

    Plotting is optional so the core experiment remains dependency-light and CPU-safe.
    The function returns paths for generated figures and a clear skip reason otherwise.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on optional local package
        return {"skipped": f"matplotlib unavailable: {exc}"}

    generated: dict[str, str] = {}
    metrics_path = out_dir / "metrics_summary.csv"
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = df["report"].astype(str).tolist()
        x = range(len(labels))
        ax.bar([i - 0.2 for i in x], df["f1"].astype(float), width=0.4, label="F1")
        ax.bar([i + 0.2 for i in x], df["roc_auc"].astype(float), width=0.4, label="ROC-AUC")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Score")
        ax.legend()
        fig.tight_layout()
        path = out_dir / "transfer_adaptation_barplot.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        generated["transfer_adaptation_barplot"] = str(path)

    for report_name in ["cic", "unsw_zero_shot", "unsw_finetuned"]:
        hist_path = out_dir / f"{report_name}_probability_histogram.csv"
        if not hist_path.exists():
            continue
        hist = pd.read_csv(hist_path)
        fig, ax = plt.subplots(figsize=(7, 4))
        centers = (hist["lower"] + hist["upper"]) / 2.0
        ax.step(centers, hist["count_normal_or_benign"], where="mid", label="normal/benign")
        ax.step(centers, hist["count_attack"], where="mid", label="attack")
        ax.set_xlabel("Predicted attack probability")
        ax.set_ylabel("Count")
        ax.legend()
        fig.tight_layout()
        path = out_dir / f"{report_name}_probability_histogram.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        generated[f"{report_name}_probability_histogram"] = str(path)

    return generated
