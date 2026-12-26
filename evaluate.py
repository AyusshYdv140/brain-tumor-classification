import argparse
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from config import CHECKPOINTS, CLASS_NAMES, MODEL_NAMES, REPORTS
from modeling import dataset_at, load_checkpoint, select_device

def main():
    p = argparse.ArgumentParser(description="Evaluate a saved checkpoint on the test split")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    p.add_argument("--output", type=Path, default=REPORTS)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    device = select_device()
    checkpoint = a.checkpoints / f"{a.model}.pt"
    model, size, synthetic_training = load_checkpoint(checkpoint, a.model, device)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    dataset = dataset_at(a.data, "test", size)
    manifest_path = a.data / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    actual, probabilities = [], []
    with torch.inference_mode():
        for images, labels in DataLoader(dataset, batch_size=a.batch_size):
            actual.extend(labels.tolist())
            probabilities.extend(model(images.to(device)).softmax(1).cpu().tolist())
    y = np.asarray(actual)
    probs = np.asarray(probabilities)
    predicted = probs.argmax(axis=1)
    ids = list(range(len(CLASS_NAMES)))
    matrix = confusion_matrix(y, predicted, labels=ids)
    report = {
        "model": a.model, "test_images": len(y), "classes": list(CLASS_NAMES),
        "checkpoint_sha256": digest, "dataset_manifest": manifest, "image_size": size,
        "synthetic_data": synthetic_training or (a.data / ".synthetic-data").is_file(),
        "accuracy": float(accuracy_score(y, predicted)),
        "classification_report": classification_report(y, predicted, labels=ids,
            target_names=CLASS_NAMES, output_dict=True, zero_division=0),
        "confusion_matrix": matrix.tolist(), "roc_auc_ovr": {},
    }
    out = a.output / a.model
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test confusion matrix — {a.model}")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, label in enumerate(CLASS_NAMES):
        binary = (y == i).astype(int)
        if len(np.unique(binary)) < 2:
            report["roc_auc_ovr"][label] = None
            continue
        auc = float(roc_auc_score(binary, probs[:, i]))
        report["roc_auc_ovr"][label] = auc
        fpr, tpr, _ = roc_curve(binary, probs[:, i])
        ax.plot(fpr, tpr, label=f"{label} (AUC {auc:.3f})")
    scores = [x for x in report["roc_auc_ovr"].values() if x is not None]
    report["macro_roc_auc"] = float(np.mean(scores)) if scores else None
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC (one vs rest)")
    if scores:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=130)
    plt.close(fig)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
if __name__ == "__main__":
    main()
