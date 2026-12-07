"""Predict fire / smoke / no_fire for one image or every image in a folder.

Usage (from the project root):
    python -m src.predict --image path/to/image.jpg
    python -m src.predict --image path/to/image.jpg --save
    python -m src.predict --image path/to/folder/
    python -m src.predict --image path/to/image.jpg --threshold 0.60 --show
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets VS Code's "Run" button work

import cv2  # noqa: E402

from src.config import (  # noqa: E402
    CLASS_NAMES, CONFIDENCE_THRESHOLD, IMAGE_EXTENSIONS, OUTPUT_DIR,
)
from src.data_pipeline import read_image_bgr, write_image  # noqa: E402
from src.inference import decide, draw_overlay, load_trained_model, predict_frame  # noqa: E402


def collect_images(target):
    target = Path(target)
    if target.is_dir():
        return sorted(p for p in target.iterdir()
                      if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return [target]


def predict_one(model, image_path, threshold, save=False, show=False):
    """Classify one image. Returns (label, confidence) or None if unreadable."""
    frame = read_image_bgr(image_path)
    if frame is None:
        print(f"ERROR: could not read image (missing or corrupt): {image_path}")
        return None

    probabilities = predict_frame(model, frame)
    label, confidence = decide(probabilities, threshold)

    print(f"\nImage     : {image_path}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print("Class probabilities:")
    for name, score in zip(CLASS_NAMES, probabilities):
        print(f"  {name:8s}: {score:.2%}")

    if save or show:
        annotated = draw_overlay(frame.copy(), label, confidence, probabilities)
        if save:
            out_path = OUTPUT_DIR / "predictions" / f"{Path(image_path).stem}_pred.jpg"
            if write_image(out_path, annotated):
                print(f"Annotated image saved to: {out_path}")
        if show:
            cv2.imshow("Prediction (press any key to close)", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return label, confidence


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fire and smoke image classifier")
    parser.add_argument("--image", required=True, help="Path to an image, or a folder of images")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD,
                        help="below this confidence the result is 'uncertain' (default 0.50)")
    parser.add_argument("--save", action="store_true",
                        help="save an annotated copy to outputs/predictions/")
    parser.add_argument("--show", action="store_true", help="open the annotated image in a window")
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    target = Path(args.image)
    if not target.exists():
        print(f"ERROR: path does not exist: {target}")
        return 1
    images = collect_images(target)
    if not images:
        print(f"ERROR: no images found in folder: {target}")
        return 1

    try:
        model = load_trained_model()
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        return 1

    failures = 0
    for image_path in images:
        try:
            result = predict_one(model, image_path, args.threshold, args.save, args.show)
        except cv2.error as error:
            print(f"ERROR: cannot show window ({error}). Install the GUI build: "
                  "pip uninstall -y opencv-python-headless && pip install opencv-python")
            return 1
        failures += result is None
    return 1 if failures == len(images) else 0


if __name__ == "__main__":
    sys.exit(main())
