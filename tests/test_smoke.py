"""Offline smoke tests - no dataset, no internet, no pretrained weights needed.

Run from the project root:   pytest -q
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import prepare_data  # noqa: E402
from src.config import CLASS_NAMES, IMAGE_SIZE  # noqa: E402
from src.data_pipeline import (  # noqa: E402
    DatasetError, list_split, preprocess_bgr, read_image_bgr, write_image,
)


def _make_images(folder, count, seed):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        # random noise => every file is unique (no accidental duplicates)
        write_image(folder / f"img_{i}.jpg", rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))


def test_preprocess_shape_dtype_and_rgb_order():
    bgr = np.zeros((100, 50, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # pure blue in BGR
    out = preprocess_bgr(bgr)
    assert out.shape == (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
    assert out.dtype == np.float32
    assert out[..., 2].min() == 255 and out[..., 0].max() == 0  # blue is channel 2 in RGB


def test_unicode_path_roundtrip(tmp_path):
    path = tmp_path / "bild_äöü_火.png"
    assert write_image(path, np.full((10, 10, 3), 7, dtype=np.uint8))
    assert read_image_bgr(path).shape == (10, 10, 3)


def test_unreadable_image_returns_none(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    assert read_image_bgr(bad) is None
    assert read_image_bgr(tmp_path / "missing.jpg") is None


def test_list_split_errors_are_clear(tmp_path):
    with pytest.raises(DatasetError):
        list_split(tmp_path / "does_not_exist")
    (tmp_path / "fire").mkdir()
    with pytest.raises(DatasetError):
        list_split(tmp_path)  # exists but empty
    _make_images(tmp_path / "fire", 2, 0)
    with pytest.raises(DatasetError):
        list_split(tmp_path)  # other classes missing
    paths, labels, counts = list_split(tmp_path, require_all_classes=False)
    assert counts == {"fire": 2, "no_fire": 0, "smoke": 0} and len(paths) == len(labels) == 2


def test_prepare_data_split_is_stratified_and_leak_free(tmp_path):
    src, dest = tmp_path / "raw", tmp_path / "out"
    for folder, seed in (("Fire", 1), ("Smoke", 2), ("Neutral", 3)):
        _make_images(src / "Train" / folder, 20, seed)
    # an exact duplicate must be dropped
    (src / "Train" / "Fire" / "dup.jpg").write_bytes((src / "Train" / "Fire" / "img_0.jpg").read_bytes())

    assert prepare_data.main(["--source", str(src), "--dest", str(dest)]) == 0
    hashes = {}
    for split in prepare_data.SPLIT_NAMES:
        for cls in CLASS_NAMES:
            files = list((dest / split / cls).glob("*"))
            assert files, f"{split}/{cls} is empty"
            hashes.setdefault(cls, []).extend(prepare_data.file_hash(p) for p in files)
    assert all(len(v) == 20 for v in hashes.values())  # 20 unique per class, duplicate removed
    assert all(len(set(v)) == len(v) for v in hashes.values())  # no image in two splits
    # refuses to mix with existing data without --force
    assert prepare_data.main(["--source", str(src), "--dest", str(dest)]) == 1


def test_model_builds_and_outputs_probabilities():
    from src.model import build_model, enable_fine_tuning

    model = build_model(pretrained=False)
    batch = np.random.default_rng(0).uniform(0, 255, (2, IMAGE_SIZE[1], IMAGE_SIZE[0], 3)).astype("float32")
    probs = model.predict(batch, verbose=0)
    assert probs.shape == (2, len(CLASS_NAMES))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    enable_fine_tuning(model)  # must not raise
