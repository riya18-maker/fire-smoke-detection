"""Train the fire / no_fire / smoke classifier.

Usage (from the project root):
    python -m src.train
    python -m src.train --epochs 15 --fine-tune-epochs 10
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets VS Code's "Run" button work

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # no GUI needed; avoids Tk problems on Windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from src.config import (  # noqa: E402
    BATCH_SIZE, CLASS_NAMES, EPOCHS, FINE_TUNE_EPOCHS, MODEL_PATH, OUTPUT_DIR, SEED,
    TRAIN_DIR, VAL_DIR, ensure_output_dirs,
)
from src.data_pipeline import DatasetError, make_dataset  # noqa: E402
from src.model import build_model, enable_fine_tuning  # noqa: E402


def compute_class_weights(labels):
    """Balanced class weights so a smaller class is not ignored."""
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(float)
    weights = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    return {i: float(w) for i, w in enumerate(weights)}


def _callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
    ]


def _merge(history_a, history_b):
    merged = {k: list(v) for k, v in history_a.items()}
    for key, values in history_b.items():
        merged.setdefault(key, []).extend(values)
    return merged


def save_curves(history, boundary, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(history[metric], label="Train")
        ax.plot(history[f"val_{metric}"], label="Validation")
        if boundary:
            ax.axvline(boundary - 0.5, color="grey", linestyle="--", label="Fine-tuning starts")
        ax.set(title=title, xlabel="Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the fire/smoke classifier")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="epochs for the classifier head (phase 1)")
    parser.add_argument("--fine-tune-epochs", type=int, default=FINE_TUNE_EPOCHS,
                        help="epochs of fine-tuning the backbone (phase 2); 0 to skip")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="do NOT download ImageNet weights (testing only; low accuracy)")
    args = parser.parse_args(argv)

    try:
        ensure_output_dirs()
        tf.keras.utils.set_random_seed(SEED)
        train_ds, train_labels, train_counts = make_dataset(
            TRAIN_DIR, shuffle=True, batch_size=args.batch_size)
        val_ds, _, val_counts = make_dataset(
            VAL_DIR, shuffle=False, batch_size=args.batch_size)
        print(f"Train images     : {train_counts}")
        print(f"Validation images: {val_counts}")

        class_weights = compute_class_weights(train_labels)
        print(f"Class weights    : {class_weights}")
        model = build_model(pretrained=not args.no_pretrained)
    except (DatasetError, RuntimeError) as error:
        print(f"\nERROR: {error}")
        return 1

    # ---- phase 1: train the new classification head
    print("\n=== Phase 1: training classifier head ===")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                   class_weight=class_weights, callbacks=_callbacks(), shuffle=False)
    history = {k: [float(v) for v in vals] for k, vals in h1.history.items()}
    best_val_loss = min(history["val_loss"])
    best_weights = model.get_weights()  # EarlyStopping restored the best epoch
    boundary = 0

    # ---- phase 2: fine-tune the top of the backbone
    if args.fine_tune_epochs > 0:
        print("\n=== Phase 2: fine-tuning top backbone layers ===")
        enable_fine_tuning(model)
        boundary = len(history["loss"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                       class_weight=class_weights, callbacks=_callbacks(), shuffle=False)
        history = _merge(history, {k: [float(v) for v in vals] for k, vals in h2.history.items()})
        if min(h2.history["val_loss"]) >= best_val_loss:
            print("Fine-tuning did not improve validation loss; keeping phase-1 weights.")
            model.set_weights(best_weights)
        else:
            best_val_loss = min(h2.history["val_loss"])

    model.save(MODEL_PATH)
    (OUTPUT_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    save_curves(history, boundary, OUTPUT_DIR / "training_curves.png")

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to : {MODEL_PATH}")
    print("Next step      : python -m src.evaluate   (honest metrics on the unseen test set)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
