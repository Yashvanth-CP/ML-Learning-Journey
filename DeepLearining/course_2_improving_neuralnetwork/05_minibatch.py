import numpy as np 

rng = np.random.default_rng(0)
X = rng.standard_normal(1000)
y = 2 * X + 1 + 0.5 * rng.standard_normal(1000)

# 2 Training

def train(X, y, batch_size, alpha=0.1, epoch = 5):
    rng = np.random.default_rng(1)
    m = len(X)
    w, b = 0.0, 0.0
    updates = 0

    for epoch in range(epoch):
        order = rng.permutation(m)
        X_shuf, y_shuf = X[order], y[order]

        for start in range(0, m, batch_size):
            X_batch = X_shuf[start:start + batch_size]
            y_batch = y_shuf[start:start + batch_size]

            error = w * X_batch + b - y_batch
            w -= alpha * np.mean(error * X_batch)
            b -= alpha * np.mean(error)
            updates += 1


        cost = np.mean((w * X + b - y) ** 2) /2
        print(f"epoch {epoch+1} : cost = {cost:.4f}")

    return w, b, updates

# 3 Compare three batch size 

for size in [1024,520 , 1]:
    print("batch size : ", size)
    w, b, u = train(X, y, size)
    print(f"w={w:.3f} b={b:.3f} updates={u}")
