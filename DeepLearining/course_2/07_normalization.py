import numpy as np

def batch_norm(Z, gamma, beta, running, training, momentum=0.9, eps=1e-8):
    if training:
        mu = Z.mean(axis=1, keepdims=True)     # mean of each neuron
        var = Z.var(axis=1, keepdims=True)     # variance of each neuron
        running["mu"] = momentum * running["mu"] + (1 - momentum) * mu
        running["var"] = momentum * running["var"] + (1 - momentum) * var
    else:
        mu = running["mu"]                     # use saved averages
        var = running["var"]
    Z_norm = (Z - mu) / np.sqrt(var + eps)     # normalize
    return gamma * Z_norm + beta               # scale and shift

Z = np.array([[2.0, 4.0, 6.0, 8.0]])           # 1 neuron, 4 examples
gamma = np.array([[2.0]])
beta = np.array([[1.0]])
running = {"mu": np.zeros((1, 1)), "var": np.ones((1, 1))}

print(batch_norm(Z, gamma, beta, running, training=True))

for step in range(100):                        # let the averages settle
    batch_norm(Z, gamma, beta, running, training=True)

print(batch_norm(np.array([[5.0]]), gamma, beta, running, training=False))  # about 1