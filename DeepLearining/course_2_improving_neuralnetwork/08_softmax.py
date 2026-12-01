import numpy as np
import tensorflow as tf

tf.keras.utils.set_random_seed(0)

rng = np.random.default_rng(0)
centers = np.array([[0.0, 0.0], [3.0, 3.0], [0.0, 4.0]])
X = np.vstack([c + 0.7 * rng.standard_normal((100,2)) for c in centers])
y = np.repeat([0, 1, 2], 100)

# 2 Shuffle, then split into trin and test 
order = rng.permutation(len(X))
X, y = X[order], y[order]
X_train, X_test = X[:240], X[240:]
y_train, y_test = y[:240], y[240:]

# 3 Model 
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.Keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3),
])

# 4. Loss and optimizer
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
# 5. Train
history = model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0)
print("first loss:", round(history.history["loss"][0], 3))
print("last loss :", round(history.history["loss"][-1], 3))

# 6. Test
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("test accuracy:", round(acc, 3))

# 7. Predict one new point
point = np.array([[3.0, 3.0]])
logits = model.predict(point, verbose=0)
probs = tf.nn.softmax(logits).numpy()
print("scores:", logits.round(2))
print("probs :", probs.round(3))
print("class :", np.argmax(probs))
