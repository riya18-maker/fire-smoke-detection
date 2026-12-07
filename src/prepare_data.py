"""Build data/train, data/validation and data/test from a downloaded dataset.

It scans a folder you downloaded (any depth), finds images by the NAME OF THEIR
FOLDER (Fire / Smoke / Neutral / ...), removes exact duplicate files, then makes
a reproducible stratified 70 / 15 / 15 split.

Usage (from the project root):
    python -m src.prepare_data --source "C:\\path\\to\\FIRE-SMOKE-DATASET"
    python -m src.prepare_data --source raw_data --dry-run      # preview only
    python -m src.prepare_data --check                          # count images in data/

Original files are COPIED, never moved or deleted.
"""

import argparse
import hashlib
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets VS Code's "Run" button work

from src.config import (  # noqa: E402
    CLASS_NAMES, DATA_DIR, IMAGE_EXTENSIONS, SEED, SPLIT_RATIOS,
)

SPLIT_NAMES = ("train", "validation", "test")

# Folder names (case-insensitive) mapped to our three classes.
FOLDER_ALIASES = {
    "fire": {"fire", "flame", "flames"},
    "smoke": {"smoke"},
    "no_fire": {"no_fire", "nofire", "non_fire", "neutral", "normal", "none",
                "negative", "background"},
}


def _normalise(name):
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def class_of(path, source):
    """Nearest parent folder whose name matches a class alias, else None."""
    for parent in path.relative_to(source).parents:
        name = _normalise(parent.name)
        for class_name, aliases in FOLDER_ALIASES.items():
            if name in aliases:
                return class_name
    return None


def file_hash(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_images(folder):
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def print_counts(dest):
    print(f"\nImage counts in {dest}")
    print(f"{'split':<12}" + "".join(f"{c:>10}" for c in CLASS_NAMES) + f"{'total':>10}")
    grand = 0
    for split in SPLIT_NAMES:
        counts = [count_images(dest / split / c) for c in CLASS_NAMES]
        grand += sum(counts)
        print(f"{split:<12}" + "".join(f"{n:>10}" for n in counts) + f"{sum(counts):>10}")
    print(f"{'ALL':<12}{'':>30}{grand:>10}")
    return grand


def split_counts(n, ratios):
    n_train = round(n * ratios[0])
    n_val = round(n * ratios[1])
    if n >= 3:  # make sure every split gets at least one image
        n_val = max(n_val, 1)
        n_train = min(n_train, n - n_val - 1)
    return n_train, n_val, n - n_train - n_val


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the train/validation/test split")
    parser.add_argument("--source", help="folder containing the downloaded dataset")
    parser.add_argument("--dest", default=str(DATA_DIR), help="output folder (default: ./data)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="show what would happen, copy nothing")
    parser.add_argument("--force", action="store_true",
                        help="first remove existing IMAGES inside data/<split>/<class>/ folders")
    parser.add_argument("--check", action="store_true", help="just count images already in data/")
    args = parser.parse_args(argv)
    dest = Path(args.dest).resolve()

    if args.check:
        total = print_counts(dest)
        if total == 0:
            print("\nNo images yet. See README.md, section 'Dataset'.")
        return 0
    if not args.source:
        parser.error("--source is required (or use --check)")

    source = Path(args.source).resolve()
    if not source.is_dir():
        print(f"ERROR: source folder not found: {source}")
        return 1
    if source == dest or source in dest.parents:
        print("ERROR: --source must not be the data folder itself or contain it.\n"
              "Put the downloaded dataset in a separate folder (e.g. 'raw_data/').")
        return 1

    # ---- 1. collect images by folder name, skipping exact duplicates
    by_class = {name: [] for name in CLASS_NAMES}
    seen, duplicates, unmatched = set(), 0, 0
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        class_name = class_of(path, source)
        if class_name is None:
            unmatched += 1
            continue
        digest = file_hash(path)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        by_class[class_name].append(path)

    print(f"Found: " + ", ".join(f"{c}={len(v)}" for c, v in by_class.items())
          + f" | exact duplicates skipped={duplicates} | images in unrecognised folders={unmatched}")
    empty = [c for c, v in by_class.items() if not v]
    if empty:
        print(f"ERROR: no images found for class(es): {empty}.\n"
              f"Folder names must be one of {FOLDER_ALIASES}. Check the --source path.")
        return 1

    # ---- 2. refuse to mix with existing data unless --force
    existing = sum(count_images(dest / s / c) for s in SPLIT_NAMES for c in CLASS_NAMES)
    if existing and not args.dry_run:
        if not args.force:
            print(f"ERROR: {existing} images already exist in {dest}. Re-run with --force to "
                  "replace them (only image files in data/<split>/<class>/ are removed).")
            return 1
        for s in SPLIT_NAMES:
            for c in CLASS_NAMES:
                folder = dest / s / c
                if folder.is_dir():
                    for p in folder.iterdir():
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                            p.unlink()

    # ---- 3. stratified split + copy
    rng = random.Random(args.seed)
    plan = {s: {c: [] for c in CLASS_NAMES} for s in SPLIT_NAMES}
    for class_name, files in by_class.items():
        files = list(files)
        rng.shuffle(files)
        n_train, n_val, _ = split_counts(len(files), SPLIT_RATIOS)
        plan["train"][class_name] = files[:n_train]
        plan["validation"][class_name] = files[n_train:n_train + n_val]
        plan["test"][class_name] = files[n_train + n_val:]

    for split in SPLIT_NAMES:
        for class_name in CLASS_NAMES:
            target = dest / split / class_name
            if not args.dry_run:
                target.mkdir(parents=True, exist_ok=True)
            for index, path in enumerate(plan[split][class_name]):
                if not args.dry_run:
                    shutil.copy2(path, target / f"{class_name}_{index:05d}{path.suffix.lower()}")

    if args.dry_run:
        print("\nDRY RUN - nothing copied. Planned split:")
        print(f"{'split':<12}" + "".join(f"{c:>10}" for c in CLASS_NAMES))
        for split in SPLIT_NAMES:
            print(f"{split:<12}" + "".join(f"{len(plan[split][c]):>10}" for c in CLASS_NAMES))
    else:
        print_counts(dest)
        print("\nDone. Next:  python -m src.train")
    return 0


if __name__ == "__main__":
    sys.exit(main())
