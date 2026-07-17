"""
Two-head MobileNet-style depthwise-separable conv model for the
stethoscope sound classifier. Small on purpose (~80-150K params) so it
quantizes cleanly to int8 and runs fast on the Uno Q's Cortex-A53s.

Shared backbone -> respiratory head (4-way) + cardiac head (2-way).
"""
import tensorflow as tf
from tensorflow.keras import layers, Model

N_MELS = 64
N_FRAMES = 401
N_RESP_CLASSES = 4
N_CARDIAC_CLASSES = 2


def _conv_bn_relu6(x, filters, stride, name):
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_relu6")(x)
    return x


def _depthwise_sep_block(x, filters, stride, name):
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_dw_relu6")(x)
    x = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_pw_relu6")(x)
    return x


def build_model(n_mels=N_MELS, n_frames=N_FRAMES, dropout=0.3):
    inputs = layers.Input(shape=(n_mels, n_frames, 1), name="logmel_input")

    x = _conv_bn_relu6(inputs, 32, stride=2, name="block1")
    x = _depthwise_sep_block(x, 64, stride=2, name="block2")
    x = _depthwise_sep_block(x, 128, stride=2, name="block3")
    x = _depthwise_sep_block(x, 256, stride=2, name="block4")

    x = layers.GlobalAveragePooling2D(name="gap")(x)

    resp = layers.Dense(64, activation="relu", name="resp_dense")(x)
    resp = layers.Dropout(dropout, name="resp_dropout")(resp)
    resp_out = layers.Dense(N_RESP_CLASSES, activation="softmax", name="respiratory")(resp)

    card = layers.Dense(64, activation="relu", name="cardiac_dense")(x)
    card = layers.Dropout(dropout, name="cardiac_dropout")(card)
    card_out = layers.Dense(N_CARDIAC_CLASSES, activation="softmax", name="cardiac")(card)

    model = Model(inputs=inputs, outputs={"respiratory": resp_out, "cardiac": card_out}, name="stetho_multitask")
    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()
    n_params = model.count_params()
    print(f"\nTotal params: {n_params:,}")

    # Shape sanity check: single forward pass on a dummy batch
    import numpy as np
    dummy = np.random.randn(2, N_MELS, N_FRAMES, 1).astype("float32")
    out = model(dummy, training=False)
    print("respiratory output shape:", out["respiratory"].shape)
    print("cardiac output shape:", out["cardiac"].shape)
    assert out["respiratory"].shape == (2, N_RESP_CLASSES)
    assert out["cardiac"].shape == (2, N_CARDIAC_CLASSES)
    print("Shape sanity check PASSED")
