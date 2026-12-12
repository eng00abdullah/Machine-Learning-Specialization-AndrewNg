# Week 02 - Neural Network Training (Course 2: Advanced Learning Algorithms)
# A small neural network trained with backpropagation from scratch in
# NumPy: ReLU hidden layer, softmax output, cross-entropy loss
# (videos 3-9), comparing plain gradient descent with Adam (video 11).
# Run: ~/venvs/ml/bin/python week02_code.py
# Needs: pip install numpy
# Note: tensorflow is NOT installed in this environment, so the
# TensorFlow/Keras code from the videos is reproduced here with the
# equivalent NumPy implementation. In Keras the same model is:
#   model = Sequential([Dense(32, activation="relu"),
#                       Dense(4, activation="linear")])
#   model.compile(loss=SparseCategoricalCrossentropy(from_logits=True),
#                 optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
#   model.fit(X, y, epochs=...)

import numpy as np

rng = np.random.default_rng(0)

# ---------- Data: 4-class blobs (multiclass, video 6) ----------
centers = np.array([[-2.0, 2.0], [2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]])
X_list, y_list = [], []
for k, c in enumerate(centers):
    X_list.append(rng.normal(c, 0.9, size=(150, 2)))
    y_list.append(np.full(150, k))
X = np.vstack(X_list)
y = np.concatenate(y_list)
m, n_features, n_classes = X.shape[0], 2, 4
print(f"Data: {m} examples, {n_features} features, {n_classes} classes")

# ---------- Network: 2 -> 32 (ReLU) -> 4 (softmax) ----------
def init_params(seed=1):
    r = np.random.default_rng(seed)
    return {
        "W1": r.normal(0, np.sqrt(2 / n_features), (n_features, 32)),
        "b1": np.zeros(32),
        "W2": r.normal(0, np.sqrt(2 / 32), (32, n_classes)),
        "b2": np.zeros(n_classes),
    }


def forward(params, X):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = np.maximum(0, Z1)                       # ReLU (video 3)
    Z2 = A1 @ params["W2"] + params["b2"]        # logits
    Z2s = Z2 - Z2.max(axis=1, keepdims=True)     # stability (video 9 idea)
    exp = np.exp(Z2s)
    A2 = exp / exp.sum(axis=1, keepdims=True)    # softmax (video 7)
    return Z1, A1, A2


def loss_and_grads(params, X, y):
    Z1, A1, A2 = forward(params, X)
    loss = -np.log(A2[np.arange(m), y] + 1e-12).mean()   # -log a_y
    # Backpropagation (videos 13-15): dL/dZ2 = (A2 - onehot(y)) / m
    dZ2 = A2.copy()
    dZ2[np.arange(m), y] -= 1
    dZ2 /= m
    grads = {
        "W2": A1.T @ dZ2,
        "b2": dZ2.sum(axis=0),
    }
    dA1 = dZ2 @ params["W2"].T
    dZ1 = dA1 * (Z1 > 0)                        # ReLU derivative
    grads["W1"] = X.T @ dZ1
    grads["b1"] = dZ1.sum(axis=0)
    acc = (A2.argmax(axis=1) == y).mean()
    return loss, acc, grads


def train(optimizer, lr, epochs=300):
    params = init_params()
    mt = {k: np.zeros_like(v) for k, v in params.items()}
    vt = {k: np.zeros_like(v) for k, v in params.items()}
    history = []
    for epoch in range(1, epochs + 1):
        loss, acc, grads = loss_and_grads(params, X, y)
        if epoch == 1 or epoch % 100 == 0:
            history.append((epoch, loss, acc))
        for k in params:
            if optimizer == "adam":
                mt[k] = 0.9 * mt[k] + 0.1 * grads[k]
                vt[k] = 0.999 * vt[k] + 0.001 * grads[k] ** 2
                m_hat = mt[k] / (1 - 0.9 ** epoch)
                v_hat = vt[k] / (1 - 0.999 ** epoch)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            else:  # plain gradient descent
                params[k] -= lr * grads[k]
    loss, acc, _ = loss_and_grads(params, X, y)
    return history, loss, acc


for name, opt, lr in [("Gradient descent (lr=0.1)", "gd", 0.1),
                      ("Adam (lr=0.01)", "adam", 0.01)]:
    history, loss, acc = train(opt, lr)
    print(f"\n{name}")
    for epoch, l, a in history:
        print(f"   epoch {epoch:4d}: loss {l:.4f}, train accuracy {a:.3f}")
    print(f"   final:      loss {loss:.4f}, train accuracy {acc:.3f}")

# Softmax sanity check (video 7 quiz style): probabilities sum to 1
params = init_params()
_, _, A2 = forward(params, X[:5])
print("\nSoftmax row sums (should all be 1):", np.round(A2.sum(axis=1), 6))
