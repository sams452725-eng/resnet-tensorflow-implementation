"""ResNet / PlainNet builders for ImageNet-style and CIFAR-style inputs."""
from __future__ import annotations

from typing import Callable

from tensorflow import keras
from tensorflow.keras import layers

from resnet.blocks import BasicBlock, Bottleneck, PlainBlock, conv_bn


def _imagenet_resnet(block: str, stages: list[int], input_shape: tuple[int, int, int], num_classes: int, name: str) -> keras.Model:
    inputs = keras.Input(shape=input_shape)
    x = conv_bn(64, 7, 2, name="stem")(inputs)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    for i, (n_blocks, filters) in enumerate(zip(stages, [64, 128, 256, 512])):
        for j in range(n_blocks):
            stride = 2 if (j == 0 and i > 0) else 1
            blk = BasicBlock(filters, stride, "B") if block == "basic" else Bottleneck(filters, stride)
            x = blk(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes, dtype="float32")(x)  # float32 logits for mixed precision
    return keras.Model(inputs, outputs, name=name)


def _cifar_net(n: int, input_shape: tuple[int, int, int], num_classes: int, plain: bool, name: str) -> keras.Model:
    """CIFAR architecture from paper Sec. 4.2: 6n+2 layers, filters {16, 32, 64}."""
    inputs = keras.Input(shape=input_shape)
    x = conv_bn(16, 3, 1, name="stem")(inputs)
    x = layers.ReLU()(x)
    for i, filters in enumerate([16, 32, 64]):
        for j in range(n):
            stride = 2 if (j == 0 and i > 0) else 1
            x = PlainBlock(filters, stride)(x) if plain else BasicBlock(filters, stride, shortcut="A")(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes, dtype="float32")(x)
    return keras.Model(inputs, outputs, name=name)


MODEL_BUILDERS: dict[str, Callable[..., keras.Model]] = {
    "resnet18": lambda s, c: _imagenet_resnet("basic", [2, 2, 2, 2], s, c, "resnet18"),
    "resnet34": lambda s, c: _imagenet_resnet("basic", [3, 4, 6, 3], s, c, "resnet34"),
    "resnet50": lambda s, c: _imagenet_resnet("bottleneck", [3, 4, 6, 3], s, c, "resnet50"),
    "resnet20": lambda s, c: _cifar_net(3, s, c, False, "resnet20"),
    "resnet56": lambda s, c: _cifar_net(9, s, c, False, "resnet56"),
    "plain20": lambda s, c: _cifar_net(3, s, c, True, "plain20"),
    "plain56": lambda s, c: _cifar_net(9, s, c, True, "plain56"),
}


def build_model(name: str, input_shape: tuple[int, int, int] = (32, 32, 3), num_classes: int = 10) -> keras.Model:
    if name not in MODEL_BUILDERS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](input_shape, num_classes)
