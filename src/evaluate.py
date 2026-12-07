"""Evaluate the trained model on the held-out test set.

Usage (from the project root):
    python -m src.evaluate
    python -m src.evaluate --split validation

Writes accuracy / precision / recall / F1 / confusion matrix to outputs/.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets VS Code's "Run" button work

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (  # noqa: E402
    BATCH_SIZE, CLASS_NAMES, OUTPUT_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR, ensure_output_dirs,
)
from src.data_pipeline import DatasetError, iter_image_batches, list_split  # noqa: E402
from src.inference import load_trained_model  # noqa: E402

SPLITS = {"test": TEST_DIR, "validation": VAL_DIR, "train": TRAIN_DIR}


def plot_confusion_matrix(cm, path, title):
    row_sums = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, fmt, sub in ((axes[0], cm, "d", "Counts"),
                               (axes[1], normalised, ".2f", "Row-normalised (recall)")):
        image = ax.imshow(data, cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046)
        ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel="Predicted label", ylabel="True label", title=f"{title} - {sub}")
        threshold = data.max() / 2.0 if data.max() > 0 else 0
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                ax.text(c, r, format(data[r, c], fmt), ha="center", va="center",
                        color="white" if data[r, c] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the fire/smoke classifier")
    parser.add_argument("--split", choices=SPLITS, default="test",
                        help="which data split to evaluate (default: test)")
    args = parser.parse_args(argv)
    suffix = "" if args.split == "test" else f"_{args.split}"

    try:
        ensure_output_dirs()
        paths, labels, counts = list_split(SPLITS[args.split], require_all_classes=False)
        model = load_trained_model()
    except (DatasetError, FileNotFoundError) as error:
        print(f"\nERROR: {error}")
        return 1

    print(f"Evaluating on '{args.split}' split: {counts}")
    y_true, y_pred, kept_paths = [], [], []
    for indices, batch in iter_image_batches(paths, BATCH_SIZE):
        probabilities = model.predict(batch, verbose=0)
        y_pred.extend(probabilities.argmax(axis=1).tolist())
        y_true.extend(labels[indices].tolist())
        kept_paths.extend(paths[i] for i in indices)
    if not y_true:
        print("\nERROR: none of the images could be read.")
        return 1
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    class_ids = list(range(len(CLASS_NAMES)))

    report = classification_report(
        y_true, y_pred, labels=class_ids, target_names=CLASS_NAMES,
        digits=4, zero_division=0)
    per_p, per_r, per_f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0)
    metrics = {
        "split": args.split,
        "num_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {
            name: {"precision": float(per_p[i]), "recall": float(per_r[i]),
                   "f1": float(per_f[i]), "support": int(support[i])}
            for i, name in enumerate(CLASS_NAMES)
        },
    }
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=class_ids, average=average, zero_division=0)
        metrics[f"{average}_precision"] = float(p)
        metrics[f"{average}_recall"] = float(r)
        metrics[f"{average}_f1"] = float(f)

    cm = confusion_matrix(y_true, y_pred, labels=class_ids)

    (OUTPUT_DIR / f"classification_report{suffix}.txt").write_text(report, encoding="utf-8")
    (OUTPUT_DIR / f"{args.split}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion_matrix(cm, OUTPUT_DIR / f"confusion_matrix{suffix}.png",
                          f"Confusion matrix ({args.split})")
    with open(OUTPUT_DIR / f"confusion_matrix{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, cm):
            writer.writerow([name, *row.tolist()])
    with open(OUTPUT_DIR / f"misclassified{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "true", "predicted"])
        for path, t, p in zip(kept_paths, y_true, y_pred):
            if t != p:
                writer.writerow([path, CLASS_NAMES[t], CLASS_NAMES[p]])

    print(f"\nAccuracy: {metrics['accuracy']:.4f}  ({len(y_true)} images)")
    print("\nClassification report:\n" + report)
    print("Confusion matrix (rows = true, columns = predicted):")
    print("            " + "  ".join(f"{n:>8s}" for n in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, cm):
        print(f"{name:>10s}  " + "  ".join(f"{v:8d}" for v in row))
    print(f"\nSaved to {OUTPUT_DIR}: classification_report{suffix}.txt, "
          f"{args.split}_metrics.json, confusion_matrix{suffix}.png/.csv, misclassified{suffix}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
