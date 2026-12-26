"""
CNN Step by Step (NumPy only)
Run:  python cnn_step_by_step.py

Shapes used everywhere:
  A_prev : (m, n_H_prev, n_W_prev, n_C_prev)   m images, height, width, channels
  W      : (f, f, n_C_prev, n_C)               n_C filters, each f x f x n_C_prev
  b      : (1, 1, 1, n_C)                      one bias per filter
"""
import numpy as np


# ---------------------------------------------------------------
# STEP 1: zero padding  (frame around the image)
# new size = old size + 2 * pad
# ---------------------------------------------------------------
def zero_pad(X, pad):
    # Pad ONLY height and width. m and channels get (0, 0).
    X_pad = np.pad(X,
                   ((0, 0), (pad, pad), (pad, pad), (0, 0)),
                   mode="constant", constant_values=0)
    return X_pad


# ---------------------------------------------------------------
# STEP 2: one convolution step  (the w.x + b idea on one patch)
# Z = sum(patch * W) + b
# ---------------------------------------------------------------
def conv_single_step(a_slice_prev, W, b):
    s = a_slice_prev * W        # multiply same positions
    Z = np.sum(s)               # add everything -> one number
    Z = Z + b.item()            # b has shape (1,1,1); .item() -> plain number
    return Z


# ---------------------------------------------------------------
# STEP 3: slide the filter over the whole image
# n_H = floor((n_H_prev - f + 2*pad) / stride) + 1   (same for n_W)
# patch rows: start = h*stride, end = start + f
# ---------------------------------------------------------------
def conv_forward(A_prev, W, b, hparameters):
    stride = hparameters["stride"]
    pad = hparameters["pad"]

    (m, n_H_prev, n_W_prev, n_C_prev) = A_prev.shape
    (f, f, n_C_prev, n_C) = W.shape

    n_H = (n_H_prev - f + 2 * pad) // stride + 1
    n_W = (n_W_prev - f + 2 * pad) // stride + 1

    Z = np.zeros((m, n_H, n_W, n_C))        # output volume
    A_prev_pad = zero_pad(A_prev, pad)

    for i in range(m):                      # each image
        a_prev_pad = A_prev_pad[i]          # (n_H_pad, n_W_pad, n_C_prev)
        for h in range(n_H):                # each output row
            v_start = h * stride
            v_end = v_start + f
            for w in range(n_W):            # each output column
                h_start = w * stride
                h_end = h_start + f
                for c in range(n_C):        # each filter
                    a_slice_prev = a_prev_pad[v_start:v_end, h_start:h_end, :]
                    weights = W[:, :, :, c]     # filter number c
                    biases = b[:, :, :, c]      # its bias, shape (1,1,1)
                    Z[i, h, w, c] = conv_single_step(a_slice_prev, weights, biases)

    cache = (A_prev, W, b, hparameters)
    return Z, cache


# ---------------------------------------------------------------
# STEP 4: pooling (shrink the picture, keep strongest / average signal)
# Pooling works on each channel separately, so n_C stays the same.
# ---------------------------------------------------------------
def pool_forward(A_prev, hparameters, mode="max"):
    f = hparameters["f"]
    stride = hparameters["stride"]

    (m, n_H_prev, n_W_prev, n_C_prev) = A_prev.shape
    n_H = (n_H_prev - f) // stride + 1
    n_W = (n_W_prev - f) // stride + 1
    n_C = n_C_prev

    A = np.zeros((m, n_H, n_W, n_C))

    for i in range(m):
        for h in range(n_H):
            v_start = h * stride
            v_end = v_start + f
            for w in range(n_W):
                h_start = w * stride
                h_end = h_start + f
                for c in range(n_C):
                    a_slice = A_prev[i, v_start:v_end, h_start:h_end, c]
                    if mode == "max":
                        A[i, h, w, c] = np.max(a_slice)
                    elif mode == "average":
                        A[i, h, w, c] = np.mean(a_slice)

    cache = (A_prev, hparameters)
    return A, cache


# ---------------------------------------------------------------
# TESTS
# ---------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(1)

    # Step 1
    x = np.random.randn(4, 3, 3, 2)
    x_pad = zero_pad(x, 2)
    print("zero_pad shape:", x_pad.shape, "(expected (4, 7, 7, 2))")
    assert x_pad.shape == (4, 7, 7, 2)

    # Step 2 - your hand example: patch [[1,2],[3,4]], W [[1,1],[0,0]], b=1 -> 4
    patch = np.array([[1, 2], [3, 4]]).reshape(2, 2, 1)
    Wt = np.array([[1, 1], [0, 0]]).reshape(2, 2, 1)
    bt = np.array([[[1]]])
    print("conv_single_step:", conv_single_step(patch, Wt, bt), "(expected 4)")
    assert conv_single_step(patch, Wt, bt) == 4

    # Step 3
    A_prev = np.random.randn(2, 5, 7, 4)
    W = np.random.randn(3, 3, 4, 8)
    b = np.random.randn(1, 1, 1, 8)
    Z, _ = conv_forward(A_prev, W, b, {"pad": 1, "stride": 2})
    print("conv_forward shape:", Z.shape, "(expected (2, 3, 4, 8))")
    assert Z.shape == (2, 3, 4, 8)

    # Step 4
    A_prev = np.random.randn(2, 5, 5, 3)
    A, _ = pool_forward(A_prev, {"stride": 1, "f": 3}, mode="max")
    print("max pool shape:", A.shape, "(expected (2, 3, 3, 3))")
    A, _ = pool_forward(A_prev, {"stride": 2, "f": 3}, mode="average")
    print("avg pool shape:", A.shape, "(expected (2, 2, 2, 3))")

    print("\nAll checks passed")
