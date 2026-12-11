"""Residual building blocks as ``keras.layers.Layer`` subclasses.

He et al., "Deep Residual Learning for Image Recognition", CVPR 2016.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

L2 = keras.regularizers.l2


def conv_bn(filters: int, kernel: int, stride: int = 1, wd: float = 1e-4, name: str | None = None) -> keras.Sequential:
    return keras.Sequential(
        [
            layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False,
                          kernel_initializer="he_normal", kernel_regularizer=L2(wd)),
            layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        ],
        name=name,
    )


@keras.utils.register_keras_serializable(package="resnet")
class BasicBlock(layers.Layer):
    """3x3 -> 3x3 residual block used by ResNet-18/34 and CIFAR ResNet-20/56.

    shortcut options (paper Sec. 3.3):
        "B": 1x1 projection conv when shape changes (ImageNet models)
        "A": zero-padding identity shortcut (CIFAR models, parameter free)
    """

    expansion = 1

    def __init__(self, filters: int, stride: int = 1, shortcut: str = "B", wd: float = 1e-4, **kwargs) -> None:
        super().__init__(**kwargs)
        self.filters, self.stride, self.shortcut_type, self.wd = filters, stride, shortcut, wd
        self.conv1 = conv_bn(filters, 3, stride, wd)
        self.conv2 = conv_bn(filters, 3, 1, wd)
        self.proj: keras.Sequential | None = None

    def build(self, input_shape: tf.TensorShape) -> None:
        in_ch = int(input_shape[-1])
        if (self.stride != 1 or in_ch != self.filters) and self.shortcut_type == "B":
            self.proj = conv_bn(self.filters, 1, self.stride, self.wd)
        self.in_ch = in_ch
        super().build(input_shape)

    def _shortcut(self, x: tf.Tensor, training: bool | None) -> tf.Tensor:
        if self.proj is not None:
            return self.proj(x, training=training)
        if self.stride != 1 or self.in_ch != self.filters:  # option A
            x = x[:, :: self.stride, :: self.stride, :]
            pad = self.filters - self.in_ch
            x = tf.pad(x, [[0, 0], [0, 0], [0, 0], [pad // 2, pad - pad // 2]])
        return x

    def call(self, x: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        out = tf.nn.relu(self.conv1(x, training=training))
        out = self.conv2(out, training=training)
        return tf.nn.relu(out + self._shortcut(x, training))

    def get_config(self) -> dict:
        return {**super().get_config(), "filters": self.filters, "stride": self.stride, "shortcut": self.shortcut_type, "wd": self.wd}


@keras.utils.register_keras_serializable(package="resnet")
class Bottleneck(layers.Layer):
    """1x1 -> 3x3 -> 1x1 bottleneck block used by ResNet-50/101/152."""

    expansion = 4

    def __init__(self, filters: int, stride: int = 1, wd: float = 1e-4, **kwargs) -> None:
        super().__init__(**kwargs)
        self.filters, self.stride, self.wd = filters, stride, wd
        self.conv1 = conv_bn(filters, 1, 1, wd)
        self.conv2 = conv_bn(filters, 3, stride, wd)
        self.conv3 = conv_bn(filters * self.expansion, 1, 1, wd)
        self.proj: keras.Sequential | None = None

    def build(self, input_shape: tf.TensorShape) -> None:
        if self.stride != 1 or int(input_shape[-1]) != self.filters * self.expansion:
            self.proj = conv_bn(self.filters * self.expansion, 1, self.stride, self.wd)
        super().build(input_shape)

    def call(self, x: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        out = tf.nn.relu(self.conv1(x, training=training))
        out = tf.nn.relu(self.conv2(out, training=training))
        out = self.conv3(out, training=training)
        sc = self.proj(x, training=training) if self.proj is not None else x
        return tf.nn.relu(out + sc)

    def get_config(self) -> dict:
        return {**super().get_config(), "filters": self.filters, "stride": self.stride, "wd": self.wd}


@keras.utils.register_keras_serializable(package="resnet")
class PlainBlock(layers.Layer):
    """Same as BasicBlock but WITHOUT the shortcut -> used to reproduce the degradation problem (Fig. 1, 6)."""

    expansion = 1

    def __init__(self, filters: int, stride: int = 1, wd: float = 1e-4, **kwargs) -> None:
        super().__init__(**kwargs)
        self.filters, self.stride, self.wd = filters, stride, wd
        self.conv1 = conv_bn(filters, 3, stride, wd)
        self.conv2 = conv_bn(filters, 3, 1, wd)

    def call(self, x: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        out = tf.nn.relu(self.conv1(x, training=training))
        return tf.nn.relu(self.conv2(out, training=training))

    def get_config(self) -> dict:
        return {**super().get_config(), "filters": self.filters, "stride": self.stride, "wd": self.wd}
