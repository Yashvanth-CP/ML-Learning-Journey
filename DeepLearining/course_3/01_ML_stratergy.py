"""Course 3, Week 1: ML Strategy - practice code (errors are fractions, 0.05 = 5%)"""
import numpy as np

# 1. Orthogonalization: find which stage has the problem
def diagnose(train_err, dev_err, test_err, target=0.05, gap=0.02):
    if train_err > target:
        return "Fix TRAIN: bigger network, Adam, train longer"
    if dev_err - train_err > gap:
        return "Fix DEV: more data, regularization"
    if test_err - dev_err > gap:
        return "Fix TEST: bigger dev set"
    return "Check REAL-WORLD performance"

# 2. Single number metric: precision, recall, F1
def precision_recall_f1(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))   # correct cats
    precision = tp / np.sum(y_pred == 1)         # / predicted cats
    recall = tp / np.sum(y_true == 1)            # / real cats
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1

# 3. Satisficing + optimizing: best accuracy, time <= limit
def pick_model(models, max_time_ms):
    valid = [m for m in models if m["time"] <= max_time_ms]
    return max(valid, key=lambda m: m["acc"])["name"]

# 4. Train/dev/test split sizes
def split_sizes(m, train=0.98, dev=0.01):
    n_train, n_dev = int(m * train), int(m * dev)
    return n_train, n_dev, m - n_train - n_dev

# 5. Weighted error: serious mistakes count more
def weighted_error(y_true, y_pred, weights):
    wrong = (y_true != y_pred)
    return np.sum(weights * wrong) / np.sum(weights)

# 6. Human-level performance: avoidable bias vs variance
def bias_variance(human_err, train_err, dev_err):
    avoidable_bias = train_err - human_err
    variance = dev_err - train_err
    if avoidable_bias > variance:
        return avoidable_bias, variance, "Reduce BIAS: bigger network, train longer"
    return avoidable_bias, variance, "Reduce VARIANCE: more data, regularization"

if __name__ == "__main__":
    print("1.", diagnose(0.02, 0.03, 0.12))

    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    p, r, f1 = precision_recall_f1(y_true, y_pred)
    print(f"2. precision={p:.2f} recall={r:.2f} F1={f1:.2f}")

    models = [{"name": "A", "acc": 90, "time": 80},
              {"name": "B", "acc": 92, "time": 95},
              {"name": "C", "acc": 95, "time": 1500}]
    print("3. best model:", pick_model(models, 100))

    print("4.", split_sizes(500_000))

    y_true = np.zeros(100, dtype=int)
    weights = np.array([1] * 90 + [10] * 10)         # last 10 are serious
    a = y_true.copy(); a[90:93] = 1                  # A: 3 serious mistakes
    b = y_true.copy(); b[0:5] = 1                    # B: 5 normal mistakes
    print(f"5. A={weighted_error(y_true, a, weights):.3f} "
          f"B={weighted_error(y_true, b, weights):.3f}")

    print("6.", bias_variance(0.01, 0.08, 0.10))
    print("   ", bias_variance(0.01, 0.02, 0.10))