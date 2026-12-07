"""MobileNetV2 transfer-learning classifier (fire / no_fire / smoke).

This is an IMAGE CLASSIFIER: it predicts one class for the whole image.
It does not localise fire or smoke.
"""

import tensorflow as tf

from src.config import (
    CLASS_NAMES, FINE_TUNE_LAYERS, FINE_TUNE_LEARNING_RATE, IMAGE_SIZE, LEARNING_RATE,
)

BACKBONE_NAME = "mobilenetv2_backbone"


def _augmentation():
    # Active only during training; automatically disabled for predict/evaluate.
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def build_model(pretrained=True, learning_rate=LEARNING_RATE):
    """Build and compile the model.

    Input : raw RGB pixels, float32, 0-255, shape (224, 224, 3)
    Output: softmax probabilities in the order of config.CLASS_NAMES

    Augmentation and the [-1, 1] pixel scaling are layers inside the model, so
    predict.py / webcam.py only need to feed raw RGB pixels.
    """
    weights = "imagenet" if pretrained else None
    try:
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3),
            include_top=False,
            weights=weights,
            name=BACKBONE_NAME,
        )
    except Exception as error:  # download failures surface as several error types
        if not pretrained:
            raise
        raise RuntimeError(
            "Could not load the pretrained ImageNet weights (they are downloaded "
            "once on first use, so an internet connection is required).\n"
            f"Original error: {error}\n"
            "Fix your connection and retry, or run with --no-pretrained "
            "(much lower accuracy; only for testing)."
        ) from error
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3), name="image")
    x = _augmentation()(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="scale_to_minus1_1")(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="fire_smoke_classifier")
    compile_model(model, learning_rate)
    return model


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def enable_fine_tuning(model, num_layers=FINE_TUNE_LAYERS,
                       learning_rate=FINE_TUNE_LEARNING_RATE):
    """Unfreeze the top `num_layers` backbone layers (BatchNorm stays frozen)."""
    backbone = model.get_layer(BACKBONE_NAME)
    backbone.trainable = True
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, learning_rate)  # must recompile after changing trainable flags
