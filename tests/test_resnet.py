import numpy as np
import pytest
import tensorflow as tf

from resnet.blocks import BasicBlock, Bottleneck, PlainBlock
from resnet.models import build_model


def test_basic_block_downsample_projection():
    out = BasicBlock(32, stride=2, shortcut="B")(tf.zeros((2, 16, 16, 16)))
    assert out.shape == (2, 8, 8, 32)


def test_basic_block_option_a_zero_padding():
    out = BasicBlock(32, stride=2, shortcut="A")(tf.zeros((2, 16, 16, 16)))
    assert out.shape == (2, 8, 8, 32)


def test_bottleneck_expansion():
    out = Bottleneck(16, stride=1)(tf.zeros((1, 8, 8, 32)))
    assert out.shape == (1, 8, 8, 64)


def test_plain_block_no_shortcut_shape():
    out = PlainBlock(16)(tf.zeros((1, 8, 8, 16)))
    assert out.shape == (1, 8, 8, 16)


@pytest.mark.parametrize("name", ["resnet20", "plain20", "resnet18"])
def test_models_forward(name):
    model = build_model(name, (32, 32, 3), 10)
    logits = model(np.zeros((2, 32, 32, 3), dtype="float32"), training=False)
    assert logits.shape == (2, 10)


def test_resnet20_depth_matches_paper():
    # 6n+2 layers with n=3 -> 9 residual blocks
    model = build_model("resnet20")
    n_blocks = sum(isinstance(layer, BasicBlock) for layer in model.layers)
    assert n_blocks == 9
