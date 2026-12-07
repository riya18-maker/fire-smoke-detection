"""Shared inference helpers used by predict.py, webcam.py and evaluate.py."""

import cv2
import numpy as np
import tensorflow as tf

from src.config import (
    CLASS_COLORS_BGR, CLASS_NAMES, CONFIDENCE_THRESHOLD, DISPLAY_NAMES, MODEL_PATH,
)
from src.data_pipeline import preprocess_bgr


def load_trained_model(path=MODEL_PATH):
    """Load the trained model, or raise a clear FileNotFoundError."""
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {path}\n"
            "Train it first with:  python -m src.train   (needs the dataset, see README.md)"
        )
    return tf.keras.models.load_model(path, compile=False)


def predict_frame(model, frame_bgr):
    """Classify one BGR image/frame. Returns class probabilities (len(CLASS_NAMES),)."""
    batch = np.expand_dims(preprocess_bgr(frame_bgr), axis=0)
    return model(batch, training=False).numpy()[0]


def decide(probabilities, threshold=CONFIDENCE_THRESHOLD):
    """Probabilities -> (label, confidence). Label is 'uncertain' below threshold."""
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = CLASS_NAMES[index] if confidence >= threshold else "uncertain"
    return label, confidence


def draw_overlay(frame, label, confidence, probabilities=None, fps=None):
    """Draw the prediction on a BGR frame (in place) and return it.

    The coloured banner / frame border are WHOLE-FRAME indicators: the model
    classifies the entire image and does not say WHERE fire or smoke is.
    """
    height, width = frame.shape[:2]
    scale = max(0.5, width / 960.0)
    color = CLASS_COLORS_BGR.get(label, CLASS_COLORS_BGR["uncertain"])
    font = cv2.FONT_HERSHEY_SIMPLEX

    if label in ("fire", "smoke"):
        border = max(4, int(6 * scale))
        cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, border)

    banner_h = int(52 * scale)
    cv2.rectangle(frame, (0, 0), (width, banner_h), color, -1)
    text = f"{DISPLAY_NAMES.get(label, label)}  {confidence:.1%}"
    cv2.putText(frame, text, (int(14 * scale), int(36 * scale)), font,
                0.9 * scale, (255, 255, 255), max(2, int(2 * scale)), cv2.LINE_AA)
    if fps is not None:
        fps_text = f"{fps:.0f} FPS"
        (tw, _), _ = cv2.getTextSize(fps_text, font, 0.6 * scale, 1)
        cv2.putText(frame, fps_text, (width - tw - int(14 * scale), int(34 * scale)),
                    font, 0.6 * scale, (255, 255, 255), 1, cv2.LINE_AA)

    if probabilities is not None:
        bar_w, bar_h, gap = int(150 * scale), int(14 * scale), int(8 * scale)
        y = height - int(30 * scale) - len(CLASS_NAMES) * (bar_h + gap)
        for name, p in zip(CLASS_NAMES, probabilities):
            x0 = int(14 * scale)
            cv2.rectangle(frame, (x0, y), (x0 + bar_w, y + bar_h), (40, 40, 40), -1)
            cv2.rectangle(frame, (x0, y), (x0 + int(bar_w * float(p)), y + bar_h),
                          CLASS_COLORS_BGR[name], -1)
            cv2.putText(frame, f"{DISPLAY_NAMES[name]} {p:.0%}",
                        (x0 + bar_w + int(8 * scale), y + bar_h - 2), font,
                        0.45 * scale, (255, 255, 255), 1, cv2.LINE_AA)
            y += bar_h + gap

    cv2.putText(frame, "Whole-frame classification (no localisation)",
                (int(14 * scale), height - int(10 * scale)), font, 0.4 * scale,
                (220, 220, 220), 1, cv2.LINE_AA)
    return frame
