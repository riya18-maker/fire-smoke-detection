"""Real-time fire / smoke classification from a webcam (or a video file).

Usage (from the project root):
    python -m src.webcam                       # default webcam (index 0)
    python -m src.webcam --camera 1            # another camera
    python -m src.webcam --video path/to/clip.mp4
    python -m src.webcam --video clip.mp4 --output outputs/annotated.mp4 --no-display

Keys: q or ESC = quit.

NOTE: the model classifies the WHOLE frame. The coloured banner / border is a
frame-level alert indicator, not an object-localisation bounding box.
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets VS Code's "Run" button work

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.config import CLASS_NAMES, CONFIDENCE_THRESHOLD  # noqa: E402
from src.inference import decide, draw_overlay, load_trained_model, predict_frame  # noqa: E402

WINDOW = "Fire & Smoke Detection (q / ESC to quit)"


def open_source(camera_index, video_path):
    """Open a video file or a webcam. Returns an opened cv2.VideoCapture or None."""
    if video_path:
        capture = cv2.VideoCapture(str(video_path))
        return capture if capture.isOpened() else None
    if sys.platform.startswith("win"):  # DirectShow opens faster/more reliably on Windows
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    capture = cv2.VideoCapture(camera_index)
    return capture if capture.isOpened() else None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Real-time fire/smoke classification")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--video", help="use a video file instead of a webcam")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD,
                        help="below this confidence the result is 'uncertain'")
    parser.add_argument("--smooth", type=int, default=5,
                        help="average probabilities over the last N predictions (default 5)")
    parser.add_argument("--every", type=int, default=2,
                        help="run the model on every Nth frame (default 2; 1 = every frame)")
    parser.add_argument("--output", help="optional path to save the annotated video (.mp4)")
    parser.add_argument("--no-display", action="store_true", help="do not open a window")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.smooth < 1 or args.every < 1:
        parser.error("--smooth and --every must be >= 1")

    try:
        model = load_trained_model()
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        return 1

    capture = open_source(args.camera, args.video)
    if capture is None:
        what = f"video file '{args.video}'" if args.video else f"webcam index {args.camera}"
        print(f"ERROR: could not open {what}.")
        if not args.video:
            print("  - Close other apps using the camera (Zoom, Teams, browser tabs).")
            print("  - Windows: Settings > Privacy & security > Camera > allow desktop apps.")
            print("  - Try another index, e.g.  python -m src.webcam --camera 1")
            print("  - Or test with a video file:  python -m src.webcam --video clip.mp4")
        return 1

    writer = None
    history = deque(maxlen=args.smooth)
    probabilities = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
    frame_count, fps, last_time = 0, 0.0, time.time()
    print("Running. Press 'q' or ESC in the video window to quit." if not args.no_display
          else "Running without a window.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("End of video." if args.video else "Could not read a frame from the camera.")
                break

            if frame_count % args.every == 0:
                history.append(predict_frame(model, frame))
                probabilities = np.mean(history, axis=0)
            label, confidence = decide(probabilities, args.threshold)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6) if fps else 1.0 / max(now - last_time, 1e-6)
            last_time = now
            draw_overlay(frame, label, confidence, probabilities, fps)

            if args.output:
                if writer is None:
                    out_path = Path(args.output)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    source_fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             source_fps, (width, height))
                writer.write(frame)

            if not args.no_display:
                try:
                    cv2.imshow(WINDOW, frame)
                except cv2.error:
                    print("ERROR: this OpenCV build has no GUI support. Run:\n"
                          "  pip uninstall -y opencv-python-headless\n"
                          "  pip install opencv-python")
                    return 1
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_count += 1
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass  # OpenCV build without GUI support (message already shown above)
    print(f"Processed {frame_count} frame(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
