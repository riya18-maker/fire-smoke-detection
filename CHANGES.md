# Changes from the original project

The concept is unchanged (MobileNetV2 transfer learning, 3 classes, same folders and commands).
Existing code was kept where it was sound and improved where it was not.

## Bugs fixed

| # | File | Problem in the original | Fix |
|---|---|---|---|
| 1 | `.gitignore` | `data/*` ignored the sub-folders, so the `.gitkeep` files were never committed and the empty `data/` structure would be **missing on GitHub** | `data/**/*` + `!data/**/` + `!data/**/.gitkeep` (verified with `git add -n`) |
| 2 | `data_pipeline.py`, `train.py` | Training used TensorFlow's loader, **not OpenCV**; `predict`/`webcam` used OpenCV with a different resize method → train/inference mismatch | One OpenCV function (`preprocess_bgr`) used everywhere |
| 3 | `data_pipeline.py` | `cv2.imread` fails silently on Windows paths with non-ASCII characters | `np.fromfile` + `cv2.imdecode` (and `imencode` for writing) |
| 4 | `data_pipeline.py` | Empty class folders (only `.gitkeep`) crashed deep inside TensorFlow with a confusing error | `list_split` raises `DatasetError` with clear instructions |
| 5 | `train.py` | `model.save()` after training overwrote the best checkpoint with last-epoch weights if early stopping did not trigger; checkpoint monitored `val_accuracy` but early stopping `val_loss` | Single criterion (`val_loss`), best weights always kept, one save at the end |
| 6 | `predict.py`, `webcam.py` | Pixel scaling duplicated by hand in three places (easy to get inconsistent) | Scaling is a layer **inside** the model; callers pass raw RGB pixels |
| 7 | `evaluate.py` | Dataset iterated twice (labels, then predict) and predictions could misalign if any file was unreadable; only *weighted* metrics were saved | Predictions and labels collected in one pass; per-class + macro + weighted metrics |
| 8 | `webcam.py` | Always labelled the top class (no threshold), no smoothing, crashed with a traceback when no camera existed | Threshold, smoothing, friendly errors, Windows DirectShow backend |
| 9 | All entry scripts | `python src/train.py` / VS Code's "Run" button failed (relative imports) | Absolute `src.` imports plus a small `sys.path` bootstrap, so both `python -m src.x` and the Run button work |
| 10 | Training | No augmentation, no class weighting, head-only training | Augmentation, class weights, optional fine-tuning phase |

## New files

- `src/inference.py` – shared model loading, prediction and overlay drawing
- `src/prepare_data.py` – turns a downloaded dataset into the 70/15/15 split (class mapping, exact-duplicate removal, `--dry-run`, `--check`)
- `tests/test_smoke.py`, `requirements-dev.txt` – offline tests (no dataset / internet needed)
- `.vscode/settings.json`, `.vscode/launch.json` – one-click run configurations
- `docs/.gitkeep`, `CHANGES.md`

## Modified files

`src/__init__.py`, `src/config.py`, `src/data_pipeline.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`,
`src/predict.py`, `src/webcam.py`, `requirements.txt`, `.gitignore`, `README.md`.

## `requirements.txt`

`tensorflow>=2.16,<2.23` (the old `<2.20` cap excluded Python 3.13 and the current releases), `Pillow` removed (unused; matplotlib installs it if needed).

## Output file names

Unchanged: `classification_report.txt`, `confusion_matrix.png`, `test_metrics.json`, `training_curves.png`, `training_history.json`.
New: `confusion_matrix.csv`, `misclassified.csv`.
