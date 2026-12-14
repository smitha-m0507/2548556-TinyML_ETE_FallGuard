"""Small Keras 1D CNN for fixed-length sensor recordings."""

from __future__ import annotations

from typing import Sequence

import tensorflow as tf


def build_sensor_cnn(input_shape: Sequence[int]) -> tf.keras.Model:
    """Build a compact binary classifier for (time steps, sensor features)."""
    if len(input_shape) != 2 or any(dimension <= 0 for dimension in input_shape):
        raise ValueError("input_shape must contain two positive dimensions.")

    inputs = tf.keras.Input(shape=tuple(input_shape), name="sensor_sequence")
    x = tf.keras.layers.Conv1D(
        filters=16,
        kernel_size=7,
        padding="same",
        activation="relu",
        name="conv1",
    )(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="pool1")(x)
    x = tf.keras.layers.Dropout(0.20, name="dropout1")(x)

    x = tf.keras.layers.Conv1D(
        filters=32,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv2",
    )(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="pool2")(x)
    x = tf.keras.layers.Dropout(0.20, name="dropout2")(x)

    x = tf.keras.layers.Conv1D(
        filters=48,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="conv3",
    )(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(24, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(0.30, name="dense_dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="fall_probability")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="fall_detection_1dcnn")
