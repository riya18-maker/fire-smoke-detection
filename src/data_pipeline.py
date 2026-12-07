"""Data loading and OpenCV image preprocessing.

The SAME preprocessing function (`preprocess_bgr`) is used for training,
evaluation, single-image prediction and the webcam, so the model never sees
differently-processed data at inference time than it saw during training.

Pixel scaling to [-1, 1] is done INSIDE the model (see model.py); this module
therefore always returns raw 0-255 float32 RGB images.
"""

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.config import BATCH_SIZE, CLASS_NAMES, IMAGE_EXTENSIONS, IMAGE_SIZE, SEED

DATASET_HELP = (
    "See README.md (section 'Dataset') or run:\n"
    "    python -m src.prepare_data --source <folder with fire/smoke/neutral images>"
)


class DatasetError(RuntimeError):
    """Raised when a dataset folder is missing or unusable."""


# --------------------------------------------------------------------- OpenCV
def read_image_bgr(path):
    """Read an image with OpenCV. Returns a BGR uint8 array, or None if unreadable.

    np.fromfile + cv2.imdecode is used instead of cv2.imread because imread
    fails on Windows paths containing non-ASCII characters.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image_bgr):
    """Write an image with OpenCV (Unicode-path safe). Returns True on success."""
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image_bgr)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))
    return True


def preprocess_bgr(image_bgr):
    """BGR uint8 image/frame -> RGB float32 array of shape (H, W, 3), values 0-255."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    shrinking = width > IMAGE_SIZE[0] or height > IMAGE_SIZE[1]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, IMAGE_SIZE, interpolation=interpolation)
    return resized.astype(np.float32)


def preprocess_image(image_path):
    """Read an image file and preprocess it. Raises ValueError if unreadable."""
    image = read_image_bgr(image_path)
    if image is None:
        raise ValueError(f"Could not read image (missing or corrupt): {image_path}")
    return preprocess_bgr(image)


# --------------------------------------------------------------- dataset folders
def list_split(directory, require_all_classes=True):
    """Collect image paths and integer labels from data/<split>/<class>/ folders.

    Returns (paths, labels, counts). Raises DatasetError with a clear message if
    the folder is missing/empty (instead of crashing deep inside TensorFlow).
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise DatasetError(f"Dataset folder not found: {directory}\n{DATASET_HELP}")

    paths, labels, counts = [], [], {}
    for index, name in enumerate(CLASS_NAMES):
        class_dir = directory / name
        files = []
        if class_dir.is_dir():
            files = sorted(
                p for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
        counts[name] = len(files)
        paths.extend(str(p) for p in files)
        labels.extend([index] * len(files))

    if not paths:
        raise DatasetError(
            f"No images found in {directory}. Expected sub-folders "
            f"{CLASS_NAMES} containing images.\n{DATASET_HELP}"
        )
    empty = [name for name, n in counts.items() if n == 0]
    if empty and require_all_classes:
        raise DatasetError(
            f"These class folders in {directory} contain no images: {empty}. "
            f"All of {CLASS_NAMES} are required.\n{DATASET_HELP}"
        )
    return paths, np.asarray(labels, dtype=np.int32), counts


def _load_image_py(path):
    if isinstance(path, bytes):
        path = path.decode("utf-8")
    return preprocess_image(path)


def _load_example(path, label):
    image = tf.numpy_function(_load_image_py, [path], tf.float32)
    image.set_shape((IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
    return image, label


def make_dataset(directory, shuffle, batch_size=BATCH_SIZE, require_all_classes=True):
    """Build a tf.data pipeline that loads images through OpenCV.

    Returns (dataset, labels, counts). Unreadable/corrupt images are skipped.
    """
    paths, labels, counts = list_split(directory, require_all_classes)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    dataset = dataset.map(_load_example, num_parallel_calls=tf.data.AUTOTUNE)
    if hasattr(dataset, "ignore_errors"):
        dataset = dataset.ignore_errors()
    else:  # older TensorFlow
        dataset = dataset.apply(tf.data.experimental.ignore_errors())
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset, labels, counts


def iter_image_batches(paths, batch_size=BATCH_SIZE):
    """Yield (valid_indices, batch) for a list of file paths.

    Used for evaluation, where predictions must stay aligned with labels.
    Unreadable images are skipped (their index is simply absent).
    """
    for start in range(0, len(paths), batch_size):
        indices, images = [], []
        for offset, path in enumerate(paths[start:start + batch_size]):
            image = read_image_bgr(path)
            if image is None:
                print(f"  [warning] skipping unreadable image: {path}")
                continue
            indices.append(start + offset)
            images.append(preprocess_bgr(image))
        if images:
            yield indices, np.stack(images)
