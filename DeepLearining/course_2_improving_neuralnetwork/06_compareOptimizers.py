import numpy as np
import matplotlib.pyplot as plt

# data 

rng = np.random.default_rng(0)
m = 1000
X = rng.standard_normal((m, 2)) * np.array([1.0, 0.2])
y = X @ np.array([2.0, 3.0]) + 1.0 + 0.5 * rng.standard_normal(m)
X = np.column_stack([X, np.ones(m)])

def cost(theta):
    return np.mean((X @ theta - y) ** 2) / 2

# 2 One training 

def train(name, alpha, epochs = 30, batch_size=64 ):
    rng = np.random.default_rng(1)
    theta = np.zeros(3)
    v = np.zeros(3)
    s = np.zeros(3)
    beta1, beat2, eps = 0.9, 0.999, 1e-8
    t  = 0
    history = [cost(theta)]

    for epoch in range(epochs) :
        order = rng.permutation(m)
        for start in range(0, m, batch_size):
            idx = order[start:start + batch_size]
            error = X[idx] @ theta - y[idx]
            grad = X[idx].T @ error / len(idx)
            t += 1

            if name == "Gradient descent":
                step = grad

            elif name == "Momentum":
                v = beta1 * v + (1- beta1) * grad
                step = v

            elif name == "RMSprop":
                s = 0.9 * s + 0.1 * grad ** 2
                step = grad / (np.sqrt(s) + eps)

            elif name == "Adam":
                v = beta1 * v + (1 -beta1) * grad
                s = beta1 * s + (1- beta1) * grad **2
                v_c = v / (1-beta1 ** t)
                s_c = s/ (1- beta1 ** t)
                step = v_c /(np.sqrt(s_c) + eps)

            else :
                raise ValueError ("Unknown optimizer : " + name)

            theta = theta - alpha * step

        history.append(cost(theta))

    return theta, history

# 3 Run and compare 

settings = [
    ("Gradient descent", 0.1, "#257de0", "-"),
    ("Momentum",         0.1,  "#f47230", "--"),
    ("RMSprop",          0.01, "#00b894", "-."),
    ("Adam",             0.1,  "#f2a600", ":"),
]


best = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"lowest possible cost: {cost(best):.4f}")
print(f"{'optimizer':18}{'alpha':>6}{'ep 1':>9}{'ep 5':>9}{'ep 30':>9}   w1, w2, b")

for name, alpha, color, style in settings:
    theta, h = train(name, alpha)
    print(f"{name:18}{alpha:>6}{h[1]:9.4f}{h[5]:9.4f}{h[30]:9.4f}  {np.round(theta, 2)}")
    plt.plot(h, label= f"{name} (alpha= {alpha})", color=color, linestyle=style, linewidth=2)


plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Cost J (log scale)")
plt.title("Optimizer comparison, batch size 64")
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()
plt.savefig("Optimizer_compaision.png", dpi=150)
plt.show()