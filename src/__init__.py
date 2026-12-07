"""Fire and Smoke Detection System (image classification with OpenCV + TensorFlow)."""

import os

# Keep the console readable: hide TensorFlow's informational C++ logs.
# Must be set before TensorFlow is imported anywhere, hence it lives here.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
