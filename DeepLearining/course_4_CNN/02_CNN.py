"""
Classic CNNs in Keras: LeNet-5, AlexNet, VGG-16
Run:  python classic_networks.py
Needs: pip install tensorflow
"""
import numpy as np
from tensorflow.keras import layers, models


# ---------------------------------------------------------------
# Helpers (the formulas from Week 1)
# ---------------------------------------------------------------
def out_size(n, f, pad=0, stride=1):
    """n_new = floor((n - f + 2*pad) / stride) + 1"""
    return (n - f + 2 * pad) // stride + 1


def conv_params(f, n_C_prev, n_C):
    """(f * f * n_C_prev + 1) * n_C   -> the +1 is the bias"""
    return (f * f * n_C_prev + 1) * n_C


# ---------------------------------------------------------------
# 1. LeNet-5 (1998): 32x32x1 -> 10 digits, ~60K params
# ---------------------------------------------------------------
def lenet5():
    return models.Sequential([
        layers.Input(shape=(32, 32, 1)),
        layers.Conv2D(6, 5, activation="tanh"),         # 28x28x6
        layers.AveragePooling2D(2),                     # 14x14x6
        layers.Conv2D(16, 5, activation="tanh"),        # 10x10x16
        layers.AveragePooling2D(2),                     # 5x5x16
        layers.Flatten(),                               # 400
        layers.Dense(120, activation="tanh"),
        layers.Dense(84, activation="tanh"),
        layers.Dense(10, activation="softmax"),
    ], name="LeNet5")


# ---------------------------------------------------------------
# 2. AlexNet (2012): 227x227x3 -> 1000 classes, ~60M params
# ---------------------------------------------------------------
def alexnet():
    return models.Sequential([
        layers.Input(shape=(227, 227, 3)),
        layers.Conv2D(96, 11, strides=4, activation="relu"),             # 55x55x96
        layers.MaxPooling2D(3, strides=2),                               # 27x27x96
        layers.Conv2D(256, 5, padding="same", activation="relu"),        # 27x27x256
        layers.MaxPooling2D(3, strides=2),                               # 13x13x256
        layers.Conv2D(384, 3, padding="same", activation="relu"),        # 13x13x384
        layers.Conv2D(384, 3, padding="same", activation="relu"),        # 13x13x384
        layers.Conv2D(256, 3, padding="same", activation="relu"),        # 13x13x256
        layers.MaxPooling2D(3, strides=2),                               # 6x6x256
        layers.Flatten(),                                                # 9216
        layers.Dense(4096, activation="relu"),
        layers.Dense(4096, activation="relu"),
        layers.Dense(1000, activation="softmax"),
    ], name="AlexNet")


# ---------------------------------------------------------------
# 3. VGG-16 (2014): one simple rule repeated
#    conv 3x3 "same" stride 1, pool 2x2 stride 2, ~138M params
# ---------------------------------------------------------------
def vgg_block(model, n_convs, n_filters):
    for _ in range(n_convs):
        model.add(layers.Conv2D(n_filters, 3, padding="same", activation="relu"))
    model.add(layers.MaxPooling2D(2, strides=2))


def vgg16():
    model = models.Sequential(name="VGG16")
    model.add(layers.Input(shape=(224, 224, 3)))
    for n_convs, n_filters in [(2, 64), (2, 128), (3, 256), (3, 512), (3, 512)]:
        vgg_block(model, n_convs, n_filters)          # size halves, channels grow
    model.add(layers.Flatten())                       # 7*7*512 = 25088
    model.add(layers.Dense(4096, activation="relu"))
    model.add(layers.Dense(4096, activation="relu"))
    model.add(layers.Dense(1000, activation="softmax"))
    return model


# ---------------------------------------------------------------
# Test everything
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Hand-check with our formulas
    print("LeNet conv1 size :", out_size(32, 5), "(expected 28)")
    print("LeNet conv2 size :", out_size(14, 5), "(expected 10)")
    print("AlexNet conv1    :", out_size(227, 11, stride=4), "(expected 55)")
    print("LeNet conv1 params:", conv_params(5, 1, 6), "(expected 156)")
    print("LeNet conv2 params:", conv_params(5, 6, 16), "(expected 2416)\n")

    # Build each network, push a random image through it
    for build, shape in [(lenet5, (1, 32, 32, 1)),
                         (alexnet, (1, 227, 227, 3)),
                         (vgg16, (1, 224, 224, 3))]:
        net = build()
        out = net(np.random.rand(*shape).astype("float32"))
        print(f"{net.name:8s} params = {net.count_params():>12,}   "
              f"output = {out.shape}   sum of softmax = {float(out.numpy().sum()):.2f}")

    print("\nTip: call lenet5().summary() to see every layer's output shape.")