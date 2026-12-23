"""Course 3, Week 2 (part 2): transfer learning and multi-task learning (NumPy only)."""
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logistic(X, y, w=None, alpha=0.1, steps=200):
    """Logistic regression with gradient descent. Pass w to start from old weights."""
    w = np.zeros(X.shape[1]) if w is None else w.copy()
    for _ in range(steps):
        a = sigmoid(X @ w)
        w -= alpha * X.T @ (a - y) / len(y)
    return w

def accuracy(X, y, w):
    return np.mean((sigmoid(X @ w) > 0.5) == y)

# ---- Transfer learning: learn task A (lots of data), reuse for task B (little data)
rng = np.random.default_rng(0)
n_features = 20
w_a = rng.standard_normal(n_features)                      # true rule, task A
w_b = w_a + 0.3 * rng.standard_normal(n_features)          # task B is similar, not identical

def make_data(w_true, m):
    X = rng.standard_normal((m, n_features))
    return X, (X @ w_true > 0).astype(float)

X_a, y_a = make_data(w_a, 5000)       # big task A
X_b, y_b = make_data(w_b, 25)         # tiny task B
X_test, y_test = make_data(w_b, 2000)

w_pre = train_logistic(X_a, y_a, steps=300)                           # pre-train on A
w_scratch = train_logistic(X_b, y_b, steps=50)                        # B from zero
w_transfer = train_logistic(X_b, y_b, w=w_pre, steps=50, alpha=0.01)  # B, start from A

print("Transfer learning (25 training examples for task B)")
print(f"  from scratch : {accuracy(X_test, y_test, w_scratch):.1%}")
print(f"  from task A  : {accuracy(X_test, y_test, w_transfer):.1%}")

# ---- Multi-task learning: one example can have several labels; -1 means unknown
def multitask_loss(Y, A):
    """Y: labels 1/0/-1 (unknown), A: predicted probabilities. Skip unknown labels."""
    known = (Y != -1)
    eps = 1e-12
    loss = -(Y * np.log(A + eps) + (1 - Y) * np.log(1 - A + eps))
    return np.sum(loss * known) / np.sum(known)

Y = np.array([[1, 0, -1, 0],      # car, pedestrian, stop sign, traffic light
              [0, 0,  1, 1],
              [1, -1, 0, 0]])
A = np.array([[0.9, 0.2, 0.5, 0.1],
              [0.1, 0.1, 0.8, 0.9],
              [0.8, 0.5, 0.2, 0.1]])
print("Multi-task loss:", round(multitask_loss(Y, A), 4))
print("  labels used:", int(np.sum(Y != -1)), "of", Y.size)