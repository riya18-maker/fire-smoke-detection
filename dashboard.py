"""Fire & Smoke Detection - web dashboard.

Run from the project root:
    streamlit run dashboard.py

Tabs: Try it (upload / photo) | Live webcam | Results | Test gallery | How it works.
Uses the SAME model and OpenCV preprocessing as the command-line tools and
shows friendly messages if the model, dataset or result files are missing.
"""

import json
import random
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import (  # noqa: E402
    CLASS_NAMES, CONFIDENCE_THRESHOLD, DATA_DIR, DISPLAY_NAMES, MODEL_PATH, OUTPUT_DIR, TEST_DIR,
)
from src.data_pipeline import DatasetError, list_split, read_image_bgr  # noqa: E402
from src.inference import decide, draw_overlay, load_trained_model, predict_frame  # noqa: E402
from src.prepare_data import SPLIT_NAMES, count_images  # noqa: E402
from src.webcam import open_source  # noqa: E402

COLORS = {"fire": "#C0392B", "smoke": "#F4A261", "no_fire": "#2E7D5B", "uncertain": "#808080"}
ORANGE = "#F26B3A"

st.set_page_config(page_title="Fire & Smoke Detection", page_icon="🔥", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; max-width: 1200px;}
      h1, h2, h3 {font-family: Cambria, Georgia, serif !important;}
      .hero {background: linear-gradient(120deg, #F26B3A 0%, #F4A261 100%); color: #fff;
             border-radius: 18px; padding: 1.7rem 2rem; margin-bottom: 1.2rem;}
      .hero h1 {color: #fff; margin: 0; font-size: 2.3rem; padding: 0;}
      .hero p {margin: .35rem 0 0 0; font-size: 1.05rem;}
      .chips {display: flex; gap: .6rem; margin-top: 1rem; flex-wrap: wrap;}
      .chip {background: rgba(255,255,255,.25); border-radius: 999px; padding: .3rem .95rem;
             font-weight: 600; font-size: .95rem;}
      .kpi {background: #FFF1E8; border: 1px solid #F5D5C3; border-radius: 14px; padding: 1rem 1.2rem;}
      .kpi .v {font-size: 2rem; font-weight: 700; color: #F26B3A; font-family: Cambria, Georgia, serif;}
      .kpi .l {color: #555; font-size: .9rem;}
      .result {border-radius: 16px; padding: 1.2rem 1.5rem; color: #fff; margin-bottom: .8rem;}
      .result .lab {font-size: 2.5rem; font-weight: 800; letter-spacing: .04em;
                    font-family: Cambria, Georgia, serif; line-height: 1.1;}
      .result .conf {font-size: 1.1rem; opacity: .95;}
      .pbar {margin: .55rem 0;}
      .pbar .t {display: flex; justify-content: space-between; font-size: .92rem; margin-bottom: 3px;}
      .pbar .track {background: #F3E4DA; border-radius: 8px; height: 12px; overflow: hidden;}
      .pbar .fill {height: 12px; border-radius: 8px;}
      .step {background: #FFF1E8; border: 1px solid #F5D5C3; border-radius: 14px;
             padding: 1rem 1.2rem; min-height: 9.5rem;}
      .step .n {display: inline-block; width: 30px; height: 30px; line-height: 30px; text-align: center;
                border-radius: 50%; background: #F26B3A; color: #fff; font-weight: 700; margin-right: .5rem;}
      .step b {font-size: 1.05rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
def stretch(fn, *args, **kwargs):
    """Full-width widget that works on old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    try:
        return load_trained_model(), None
    except FileNotFoundError as error:
        return None, str(error)
    except Exception as error:  # corrupt file, version mismatch, ...
        return None, f"Could not load the model: {error}"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def result_card(label, confidence):
    return (f'<div class="result" style="background:{COLORS[label]}">'
            f'<div class="lab">{DISPLAY_NAMES.get(label, label)}</div>'
            f'<div class="conf">{confidence:.1%} confidence</div></div>')


def prob_bars(probabilities):
    html = ""
    for name, p in zip(CLASS_NAMES, probabilities):
        html += (f'<div class="pbar"><div class="t"><span>{DISPLAY_NAMES[name]}</span><span>{p:.1%}</span></div>'
                 f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;background:{COLORS[name]}"></div></div></div>')
    return html


def kpi(label, value):
    return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'


def to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ data for header
metrics = read_json(OUTPUT_DIR / "test_metrics.json")
total_images = sum(count_images(DATA_DIR / s / c) for s in SPLIT_NAMES for c in CLASS_NAMES)
model, model_error = get_model()

chips = []
if metrics:
    chips.append(f"{metrics['accuracy']:.1%} test accuracy")
if total_images:
    chips.append(f"{total_images:,} images")
chips += ["3 classes: Fire · Smoke · No Fire", "OpenCV + MobileNetV2"]
st.markdown(
    '<div class="hero"><h1>Fire &amp; Smoke Detection</h1>'
    "<p>Deep-learning image classification, from photos to a live camera  |  "
    "CSE471 Deep Learning: Computer Vision  |  Riya Rajesh</p>"
    f'<div class="chips">{"".join(f"<span class=chip>{c}</span>" for c in chips)}</div></div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Confidence threshold", 0.0, 1.0, float(CONFIDENCE_THRESHOLD), 0.05,
                          help="Below this confidence the answer is shown as UNCERTAIN.")
    st.markdown("**Model**")
    if model is not None:
        st.success("Loaded: " + MODEL_PATH.name)
    else:
        st.error("Model not found")
    st.caption("The model labels the **whole image**. It does not locate fire or smoke, so there are no bounding boxes.")
    st.caption("Educational prototype, not a certified fire-alarm system.")

tab_try, tab_live, tab_results, tab_gallery, tab_how = st.tabs(
    ["Try it", "Live webcam", "Results", "Test gallery", "How it works"])

# ================================================================== TRY IT
with tab_try:
    if model is None:
        st.warning(model_error)
    source = st.radio("Input", ["Upload an image", "Take a photo with the camera"], horizontal=True)
    if source == "Upload an image":
        picked = st.file_uploader("Choose a JPG / PNG / BMP / WEBP image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    else:
        picked = st.camera_input("Take a picture")

    if picked is not None and model is not None:
        frame = cv2.imdecode(np.frombuffer(picked.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            st.error("This file could not be read as an image. Try a JPG or PNG.")
        else:
            probabilities = predict_frame(model, frame)
            label, confidence = decide(probabilities, threshold)
            left, right = st.columns([3, 2], gap="large")
            with left:
                stretch(st.image, to_rgb(draw_overlay(frame.copy(), label, confidence, probabilities)))
            with right:
                st.markdown(result_card(label, confidence), unsafe_allow_html=True)
                st.markdown("**Class probabilities**")
                st.markdown(prob_bars(probabilities), unsafe_allow_html=True)
                if label == "uncertain":
                    st.info("Confidence is below the threshold, so the result is UNCERTAIN.")
    elif picked is None:
        st.info("Upload an image or take a photo to see the prediction. For real-time video, open the **Live webcam** tab.")

# ================================================================== RESULTS
with tab_results:
    if metrics is None:
        st.info("No results yet. Train and evaluate first:  `python -m src.train`  then  `python -m src.evaluate`")
    else:
        st.subheader(f"Test-set results ({metrics.get('num_images', '?')} unseen images)")
        cols = st.columns(4)
        for col, (lab, val) in zip(cols, [("Accuracy", f"{metrics['accuracy']:.1%}"),
                                          ("Macro precision", f"{metrics['macro_precision']:.3f}"),
                                          ("Macro recall", f"{metrics['macro_recall']:.3f}"),
                                          ("Macro F1-score", f"{metrics['macro_f1']:.3f}")]):
            col.markdown(kpi(lab, val), unsafe_allow_html=True)
        st.write("")

        per_class = pd.DataFrame(metrics["per_class"]).T
        per_class.columns = ["Precision", "Recall", "F1-score", "Images"]
        per_class["Images"] = per_class["Images"].astype(int)
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Precision, recall and F1 per class**")
            try:
                long = per_class.reset_index(names="class").melt(
                    id_vars="class", value_vars=["Precision", "Recall", "F1-score"], var_name="metric")
                chart = alt.Chart(long).mark_bar().encode(
                    x=alt.X("class:N", title=None, sort=CLASS_NAMES),
                    xOffset="metric:N",
                    y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
                    color=alt.Color("metric:N", title=None,
                                    scale=alt.Scale(range=[ORANGE, "#F4A261", "#7A3B1E"])),
                    tooltip=["class", "metric", alt.Tooltip("value:Q", format=".3f")],
                ).properties(height=300)
                stretch(st.altair_chart, chart)
            except Exception:
                stretch(st.bar_chart, per_class[["Precision", "Recall", "F1-score"]])
        with right:
            st.markdown("**Confusion matrix** (rows = true class, columns = predicted)")
            try:
                cm = pd.read_csv(OUTPUT_DIR / "confusion_matrix.csv", index_col=0)
                rows = [{"true": t, "predicted": p, "count": int(cm.loc[t, p])}
                        for t in cm.index for p in cm.columns]
                base = alt.Chart(pd.DataFrame(rows)).encode(
                    x=alt.X("predicted:N", sort=CLASS_NAMES, title="Predicted"),
                    y=alt.Y("true:N", sort=CLASS_NAMES, title="True"))
                heat = base.mark_rect().encode(color=alt.Color("count:Q", scale=alt.Scale(range=["#FFF1E8", ORANGE]), legend=None))
                text = base.mark_text(fontSize=20, fontWeight="bold").encode(
                    text="count:Q", color=alt.condition(alt.datum.count > 60, alt.value("white"), alt.value("#222222")))
                stretch(st.altair_chart, (heat + text).properties(height=300))
            except Exception:
                st.info("confusion_matrix.csv not found. Run  `python -m src.evaluate`.")

        st.caption("Precision: when it says fire, how often is it right?  Recall: of all real fires, how many did it catch?  "
                   "F1: balance of both.")
        stretch(st.dataframe, per_class.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}))

        history = read_json(OUTPUT_DIR / "training_history.json")
        if history and "loss" in history and "val_loss" in history:
            st.markdown("**Training curves**")
            c1, c2 = st.columns(2, gap="large")
            for col, key, title in ((c1, "accuracy", "Accuracy"), (c2, "loss", "Loss")):
                if key in history and f"val_{key}" in history:
                    df = pd.DataFrame({"Epoch": range(1, len(history[key]) + 1),
                                       "Train": history[key], "Validation": history[f"val_{key}"]}).melt("Epoch", var_name="set")
                    ch = alt.Chart(df).mark_line(point=True).encode(
                        x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)), y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=False)),
                        color=alt.Color("set:N", title=None, scale=alt.Scale(range=[ORANGE, "#7A3B1E"]))).properties(height=260)
                    with col:
                        stretch(st.altair_chart, ch)
        try:
            wrong = pd.read_csv(OUTPUT_DIR / "misclassified.csv")
            with st.expander(f"Misclassified test images ({len(wrong)})"):
                stretch(st.dataframe, wrong)
        except (OSError, ValueError):
            pass
        st.caption("Test images come from the same dataset as the training images, so real-world accuracy can be lower.")

# ================================================================== TEST GALLERY
with tab_gallery:
    st.subheader("Random test images, predicted live")
    if model is None:
        st.warning(model_error)
    else:
        n_show = st.select_slider("How many images", options=[4, 8, 12], value=8)
        if st.button("Pick random test images and predict", type="primary"):
            try:
                paths, labels, _ = list_split(TEST_DIR, require_all_classes=False)
            except DatasetError:
                paths, labels = [], []
                st.info("No test images found in data/test. See README.md (section 'Dataset').")
            shots = []
            for i in random.sample(range(len(paths)), min(n_show, len(paths))):
                img = read_image_bgr(paths[i])
                if img is None:
                    continue
                probs = predict_frame(model, img)
                lab, conf = decide(probs, threshold)
                scale = 420 / max(img.shape[1], 1)
                small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
                shots.append((to_rgb(small), CLASS_NAMES[labels[i]], lab, conf))
            st.session_state["gallery"] = shots
        shots = st.session_state.get("gallery", [])
        if shots:
            correct = sum(1 for _, t, p, _ in shots if t == p)
            st.markdown(f"**{correct} of {len(shots)} correct** in this sample")
            grid = st.columns(4)
            for i, (img, true, pred, conf) in enumerate(shots):
                with grid[i % 4]:
                    stretch(st.image, img)
                    mark = "✓" if true == pred else "✗"
                    st.caption(f"{mark} true: {true}  →  predicted: {DISPLAY_NAMES.get(pred, pred).lower()} ({conf:.0%})")
        else:
            st.info("Click the button to test the model on random images it has never seen.")

# ================================================================== HOW IT WORKS
with tab_how:
    st.subheader("Pipeline: Data → Preprocess → Model → Train → Evaluate → Use")
    steps = [
        ("Data", "Fire-Smoke-Dataset, 3,000 images. Neutral = No Fire. Exact duplicates removed, then a 70 / 15 / 15 split."),
        ("Preprocess (OpenCV)", "Read the image, convert BGR to RGB, resize to 224 × 224. The same code is used for training, photos and webcam."),
        ("Model", "MobileNetV2 pretrained on ImageNet (transfer learning), then global average pooling, dropout 0.25 and dense 3 with softmax."),
        ("Train", "Phase 1 trains only the new layers. Phase 2 fine-tunes the top 40 layers gently. Early stopping and class weights."),
        ("Evaluate", "Accuracy, precision, recall, F1-score and confusion matrix on the unseen test set."),
        ("Use", "Image prediction and real-time webcam, in this dashboard or with the terminal commands."),
    ]
    for row in range(2):
        cols = st.columns(3, gap="medium")
        for col, i in zip(cols, range(row * 3, row * 3 + 3)):
            title, body = steps[i]
            col.markdown(f'<div class="step"><span class="n">{i + 1}</span><b>{title}</b><p style="margin-top:.6rem">{body}</p></div>',
                         unsafe_allow_html=True)
        st.write("")

    st.markdown("**Why these choices?**")
    with st.expander("Why convert BGR to RGB?"):
        st.write("OpenCV reads colours in B-G-R order, but MobileNetV2 was trained on R-G-B images. Without the conversion, "
                 "red and blue swap places and a fire would look blue to the model.")
    with st.expander("Why resize to 224 × 224?"):
        st.write("Every image must have the same size, and 224 × 224 is the size MobileNetV2 was trained on, "
                 "so it gives the best use of its pretrained knowledge.")
    with st.expander("What does frozen and fine-tuning mean?"):
        st.write("Frozen layers keep their learned weights and do not change during training. First only my new layers learn "
                 "(the pretrained part is frozen). In fine-tuning, the top 40 layers are unfrozen and trained with a very small "
                 "learning rate, so the model adapts gently to fire and smoke without losing what it already knows.")
    with st.expander("Why does the model need my dataset if it is pretrained?"):
        st.write("MobileNetV2 was trained on 1,000 everyday ImageNet categories and has no Fire, Smoke or No-Fire class. "
                 "My dataset teaches the new final layers those three classes and lets me test the result honestly.")

    st.subheader("Dataset on this computer")
    counts = pd.DataFrame({s: {n: count_images(DATA_DIR / s / n) for n in CLASS_NAMES} for s in SPLIT_NAMES}).T
    counts["total"] = counts.sum(axis=1)
    if counts["total"].sum() == 0:
        st.info("No dataset images found in data/. See README.md (section 'Dataset') to download and prepare them.")
    else:
        stretch(st.dataframe, counts)

# ================================================================== LIVE WEBCAM (kept LAST: its loop blocks the script)
with tab_live:
    st.subheader("Live webcam")
    st.caption("This uses the camera of the computer that runs the dashboard. Switch it off before leaving this tab.")
    c1, c2, c3 = st.columns([1, 1, 2])
    camera_index = c1.selectbox("Camera", [0, 1, 2])
    smooth = c2.slider("Smoothing (frames)", 1, 10, 5)
    video_path = c3.text_input("Or a video file path (optional)", "")
    running = st.toggle("Start live detection", key="cam_on")
    left, right = st.columns([3, 2], gap="large")
    frame_box, side_box = left.empty(), right.empty()

    if not running:
        frame_box.info("Switch on **Start live detection**. Your camera will start and each frame is classified.")
    elif model is None:
        st.warning(model_error)
    else:
        capture = open_source(camera_index, video_path.strip().strip('"') or None)
        if capture is None:
            st.error("Could not open the camera or video. Close other apps that use the camera "
                     "(Zoom, Teams), allow camera access in Windows Privacy settings, or try another camera number.")
        else:
            history, n, fps, last = deque(maxlen=smooth), 0, 0.0, time.time()
            probabilities = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
            try:
                while st.session_state.get("cam_on"):
                    ok, frame = capture.read()
                    if not ok:
                        if video_path.strip():  # loop a video file
                            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        st.error("Could not read a frame from the camera.")
                        break
                    if n % 2 == 0:
                        history.append(predict_frame(model, frame))
                        probabilities = np.mean(history, axis=0)
                    label, confidence = decide(probabilities, threshold)
                    now = time.time()
                    fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1.0 / max(now - last, 1e-6)
                    last = now
                    draw_overlay(frame, label, confidence, probabilities, fps)
                    frame_box.image(to_rgb(frame), channels="RGB")
                    if n % 3 == 0:
                        side_box.markdown(result_card(label, confidence) + prob_bars(probabilities)
                                          + f'<p style="color:#777">{fps:.0f} frames per second</p>',
                                          unsafe_allow_html=True)
                    n += 1
                    time.sleep(0.01)
            finally:
                capture.release()
