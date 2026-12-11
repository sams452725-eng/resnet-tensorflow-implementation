"""tf.data input pipeline for CIFAR-10/100 with on-the-fly augmentation."""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

AUTOTUNE = tf.data.AUTOTUNE
MEAN = tf.constant([0.4914, 0.4822, 0.4465])
STD = tf.constant([0.2470, 0.2435, 0.2616])


def _normalize(x: tf.Tensor) -> tf.Tensor:
    return (tf.cast(x, tf.float32) / 255.0 - MEAN) / STD


def _augment(x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    # paper Sec 4.2: 4-pixel padding + random 32x32 crop + horizontal flip
    x = tf.image.pad_to_bounding_box(x, 4, 4, 40, 40)
    x = tf.image.random_crop(x, (32, 32, 3))
    x = tf.image.random_flip_left_right(x)
    return x, y


def load_cifar(dataset: str, batch_size: int, val_split: float = 0.1) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, int]:
    loader = keras.datasets.cifar10 if dataset == "cifar10" else keras.datasets.cifar100
    (x_train, y_train), (x_test, y_test) = loader.load_data()
    num_classes = 10 if dataset == "cifar10" else 100
    y_train, y_test = y_train.squeeze(), y_test.squeeze()
    n_val = int(len(x_train) * val_split)
    x_val, y_val = x_train[:n_val], y_train[:n_val]
    x_train, y_train = x_train[n_val:], y_train[n_val:]

    train = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(10_000)
        .map(lambda x, y: _augment(_normalize(x), y), num_parallel_calls=AUTOTUNE)
        .batch(batch_size, drop_remainder=True)
        .prefetch(AUTOTUNE)
    )

    def _eval_ds(x, y):
        return tf.data.Dataset.from_tensor_slices((x, y)).map(lambda a, b: (_normalize(a), b), num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)

    return train, _eval_ds(x_val, y_val), _eval_ds(x_test, y_test), num_classes
