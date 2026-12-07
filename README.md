# Fire & Smoke Detection System

A computer-vision project that classifies an image or a live webcam frame into **fire**, **smoke** or **no_fire**.
It uses **OpenCV** for image preprocessing and **MobileNetV2 transfer learning** (TensorFlow / Keras) for the deep-learning classifier.

> **Important:** This is an educational prototype, **not** a certified fire-alarm or life-safety system. It can make mistakes. Never rely on it for emergency decisions.

> **What it is and is not:** the model is an **image classifier**. It gives one label for the *whole* image/frame.
> It does **not** locate fire or smoke, so there are no object-detection bounding boxes. In the webcam/prediction window a
> coloured banner and frame border act as a *whole-frame alert indicator* only.

---

## 1. Features

- OpenCV preprocessing (read, BGR→RGB, resize) shared by training, evaluation, prediction and webcam
- Two-phase transfer learning (train head → fine-tune top layers), data augmentation, class weighting
- Evaluation: accuracy, precision, recall, F1-score, confusion matrix, list of misclassified images
- Single-image / folder prediction with class probabilities and optional annotated output
- Real-time webcam (or video file) detection with confidence score, smoothing and FPS
- Dataset preparation script: class mapping, exact-duplicate removal, reproducible 70/15/15 split
- Clear error messages when the dataset or model is missing (no crashes)
- Relative paths only; works on Windows, macOS and Linux

## 2. Project structure

```text
fire_smoke_detection/
├── data/                  # YOU add images here (git ignores the images, keeps the folders)
│   ├── train/{fire,no_fire,smoke}/
│   ├── validation/{fire,no_fire,smoke}/
│   └── test/{fire,no_fire,smoke}/
├── models/                # trained model is saved here (not committed)
├── outputs/               # reports, plots, annotated results (not committed)
├── docs/                  # put result screenshots here for the README
├── src/
│   ├── config.py          # paths and hyper-parameters
│   ├── data_pipeline.py   # OpenCV preprocessing + dataset loading
│   ├── model.py           # MobileNetV2 classifier
│   ├── train.py           # training (+ validation)
│   ├── evaluate.py        # test-set metrics and confusion matrix
│   ├── predict.py         # image / folder prediction
│   ├── webcam.py          # real-time webcam / video detection
│   ├── inference.py       # shared prediction + overlay helpers
│   └── prepare_data.py    # builds the train/validation/test split
├── tests/test_smoke.py    # offline tests (no dataset or internet needed)
├── .vscode/               # VS Code run configurations
├── requirements.txt
├── requirements-dev.txt   # + pytest
└── README.md
```

## 3. Installation

Requirements: **Python 3.10 – 3.13** (64-bit). Python 3.11 or 3.12 is the safest choice for TensorFlow. An internet connection is needed once, to download the ImageNet pretrained weights (~10 MB) during the first training run.

### Windows (VS Code terminal, PowerShell)

```powershell
cd fire_smoke_detection
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked ("running scripts is disabled"), run once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again.
Then in VS Code press **Ctrl+Shift+P → Python: Select Interpreter → `.venv`**.

### macOS / Linux

```bash
cd fire_smoke_detection
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Check the install: `python -c "import tensorflow as tf, cv2; print(tf.__version__, cv2.__version__)"`

## 4. Dataset

The `data/` folders ship **empty**. No images and no results are included. You must download a dataset yourself.

### Recommended: Fire-Smoke-Dataset (DeepQuestAI) — has exactly the 3 classes

- Repository: <https://github.com/DeepQuestAI/Fire-Smoke-Dataset>
- Direct download (≈ 320 MB, 3,000 JPG images: 1,000 each of **Fire**, **Smoke**, **Neutral**):
  <https://github.com/DeepQuestAI/Fire-Smoke-Dataset/releases/download/v1/FIRE-SMOKE-DATASET.zip>
- "Neutral" means neither fire nor smoke, so it maps to this project's `no_fire` class.
- The repository does not state a licence. Check it before redistributing images, and do not upload them to GitHub.

**Windows PowerShell** (run from the project root):

```powershell
Invoke-WebRequest -Uri "https://github.com/DeepQuestAI/Fire-Smoke-Dataset/releases/download/v1/FIRE-SMOKE-DATASET.zip" -OutFile raw_data.zip
Expand-Archive raw_data.zip -DestinationPath raw_data
python -m src.prepare_data --source raw_data
```

(Or download the ZIP in your browser, extract it to a folder named `raw_data` inside the project, and run the last command.)

`prepare_data` reads the folder names (Fire / Smoke / Neutral), **copies** the images (originals are untouched), removes exact duplicate files, and creates a reproducible stratified split:

| Split | Share | Purpose |
|---|---|---|
| `data/train/` | 70 % | learn the weights |
| `data/validation/` | 15 % | tune / early stopping during training |
| `data/test/` | 15 % | final, unbiased evaluation (never used for training) |

On the DeepQuest download this produced 2,931 unique images (940 fire / 998 no_fire / 993 smoke; 69 exact duplicate files were dropped).
Useful options: `--dry-run` (preview), `--force` (replace an earlier split), `--check` (count images in `data/`).

### Manual placement (any dataset)

Put images in exactly these folders (`.jpg .jpeg .png .bmp .webp`; folder names are case-sensitive on macOS/Linux):

```text
data/train/fire/        data/train/no_fire/        data/train/smoke/
data/validation/fire/   data/validation/no_fire/   data/validation/smoke/
data/test/fire/         data/test/no_fire/         data/test/smoke/
```

Keep near-identical images (e.g. frames from the same video) inside a single split, otherwise test accuracy will be inflated.

### Other sources (to enlarge or diversify the data)

- **D-Fire** (21,527 images, YOLO bounding-box labels for *fire* and *smoke*, includes images with neither): <https://gaiasd.github.io/DFireDataset> — download links are on that page. It is an *object-detection* dataset, so to use it here you must convert each image to one class (and decide how to treat the 4,658 images that contain both fire and smoke).
- **Roboflow Universe** "fire smoke" datasets, e.g. <https://universe.roboflow.com/firedetection-iiutc/firesmoke> — check each dataset's licence and export in a *folder/classification* format.
- Add your own "hard negatives" to `no_fire` (sunsets, orange lights, fog, steam, cooking, clouds) to reduce false alarms.

## 5. Run (VS Code terminal, from the project root)

```bash
# 1. Prepare data (once)
python -m src.prepare_data --source raw_data
python -m src.prepare_data --check

# 2. Train  -> models/fire_smoke_mobilenetv2.keras, outputs/training_curves.png
python -m src.train

# 3. Evaluate on the held-out test set -> outputs/
python -m src.evaluate

# 4. Predict one image (add --save to write outputs/predictions/<name>_pred.jpg)
python -m src.predict --image data/test/fire/fire_00000.jpg --save
python -m src.predict --image data/test/smoke            # a whole folder

# 5. Real-time webcam (press q or ESC to quit)
python -m src.webcam
python -m src.webcam --camera 1                          # another camera
python -m src.webcam --video path/to/clip.mp4            # video file instead of a camera
```

Optional: `python -m src.train --epochs 15 --fine-tune-epochs 10`, `python -m src.predict --image x.jpg --threshold 0.6`,
`python -m src.webcam --smooth 8 --every 1`, and `pip install -r requirements-dev.txt && pytest -q` for the offline tests.
The **Run and Debug** panel in VS Code also contains one-click configurations for each step.

Training runs on the CPU unless you have a supported GPU setup; time depends on your computer and dataset size.

## 6. Method

1. **Preprocess (OpenCV):** decode image → BGR→RGB → resize to 224×224 (`INTER_AREA` when shrinking, `INTER_LINEAR` when enlarging). The same function is used everywhere. Pixel scaling to [-1, 1] happens inside the model.
2. **Augmentation** (training only, inside the model): horizontal flip, ±5 % rotation, 10 % zoom, 10 % contrast.
3. **Model:** ImageNet-pretrained MobileNetV2 → global average pooling → dropout 0.25 → 3-way softmax.
4. **Training:** phase 1 trains only the new head (Adam 1e-3); phase 2 unfreezes the top 40 backbone layers (BatchNorm frozen) at 1e-5. Early stopping and learning-rate reduction watch validation loss; class weights compensate imbalance. The weights with the best validation loss are kept.
5. **Prediction:** the highest-probability class is reported. If its confidence is below `--threshold` (default 0.50) the result is shown as *uncertain*. The webcam averages the last 5 predictions to reduce flicker.

## 7. Model evaluation

`python -m src.evaluate` writes to `outputs/`:

| File | Content |
|---|---|
| `test_metrics.json` | accuracy; per-class and macro / weighted precision, recall, F1 |
| `classification_report.txt` | the same as a readable table |
| `confusion_matrix.png` / `.csv` | counts and row-normalised matrix |
| `misclassified.csv` | every wrong test image, for error analysis |



| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| fire | 0.943 | 0.936 | 0.939 | 141 |
| no_fire | 0.980 | 0.966 | 0.973 | 149 |
| smoke | 0.928 | 0.946 | 0.937 | 149 |
| **Accuracy** | | | 0.950 | 439 |

![Confusion matrix](docs/confusion_matrix.png)

Evaluated on a held-out test set of 439 images from the DeepQuestAI Fire-Smoke-Dataset (train/validation/test = 70/15/15, exact duplicates removed). The test images come from the same source as the training images, so real-world accuracy (for example webcam use under different lighting) can be lower. The most common error is confusion between fire and smoke.

Recall for `fire` and `smoke` matters most for an alarm use-case (a missed fire is worse than a false alarm); precision tells you how often an alert is real.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `ERROR: No images found in .../data/train` | add the dataset (section 4) |
| `ERROR: Trained model not found` | run `python -m src.train` first |
| `Could not load the pretrained ImageNet weights` | connect to the internet and retry |
| `No matching distribution found for tensorflow` | use a 64-bit Python 3.10 – 3.13 |
| `DLL load failed` on Windows | install the *Microsoft Visual C++ Redistributable (x64)* |
| Webcam does not open | close Zoom/Teams/browser tabs; allow camera access for desktop apps in Windows Privacy settings; try `--camera 1` |
| `no GUI support` / window does not open | `pip uninstall -y opencv-python-headless` then `pip install opencv-python` |
| Out of memory while training | `python -m src.train --batch-size 16` |
| Predictions are poor | more varied data, especially hard negatives; compare against `outputs/misclassified.csv` |

## 9. Limitations and responsible use

- Whole-image classification: it cannot say *where* the fire or smoke is, or how many there are.
- Performance depends entirely on data quality and coverage. Reflections, orange lighting, sunsets, fog, steam, dust and cooking can cause false alarms; small or distant flames can be missed.
- Webcam speed depends on your CPU; use `--every 3` to run the model less often.
- A production fire-safety system needs independent validation, calibrated alert logic, fail-safe hardware and certified detectors.

## 10. Publishing to GitHub

Do this from the project root. Images, model weights, `.venv` and `outputs/` are already excluded by `.gitignore`.

```bash
git init
git add .
git status                      # review: you should see only code, README, folders (.gitkeep), tests
git commit -m "Initial commit: fire and smoke detection system"
git branch -M main
git remote add origin <YOUR-GITHUB-REPOSITORY-URL>
git push -u origin main
```

If the GitHub repository already contains files, do **not** force-push. Instead run `git clone <YOUR-GITHUB-REPOSITORY-URL>`, copy this project's files into the clone, review `git status` / `git diff`, then commit and push normally.

To share the trained model, attach `models/fire_smoke_mobilenetv2.keras` to a GitHub *Release* instead of committing it.

## 11. Licence

No licence has been chosen yet. Add a `LICENSE` file (for example MIT) before others reuse the code, and respect the licence of whichever dataset you use.
