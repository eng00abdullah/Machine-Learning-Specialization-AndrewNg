# Week 03 - Classification
# Logistic regression with gradient descent, implemented from scratch
# the way the videos build it (videos 2-7).
# Run: ~/venvs/ml/bin/python week03_code.py
# Needs: pip install numpy scikit-learn

import numpy as np

rng = np.random.default_rng(0)


def sigmoid(z):
    """Sigmoid (logistic) function g(z) = 1 / (1 + e^-z), video 2."""
    return 1 / (1 + np.exp(-z))


# ---------- 1. Sigmoid sanity checks (video 2) ----------
print("1. Sigmoid g(z) = 1 / (1 + e^-z)")
for z in [-100, -3, 0, 3, 100]:
    print(f"   g({z:+4d}) = {sigmoid(z):.4f}")


# ---------- 2. Classification data: tumor size + age (videos 1-3) ----------
# Synthetic data: benign tumors smaller/younger, malignant larger/older.
n = 50
benign = np.column_stack([rng.normal(2.0, 0.7, n), rng.normal(42, 8, n)])
malignant = np.column_stack([rng.normal(4.8, 0.8, n), rng.normal(58, 8, n)])
X = np.vstack([benign, malignant])
y = np.array([0] * n + [1] * n)
m = len(y)
print(f"\n2. Training set: m = {m} examples, features = tumor size, age")

# Feature scaling (video 6): similar ranges help gradient descent.
mu, sigma = X.mean(axis=0), X.std(axis=0)
X_scaled = (X - mu) / sigma


def compute_cost(w, b, X, y, lam=0.0):
    """Logistic cost J(w,b), videos 5 and 7 (lam = regularization)."""
    f = sigmoid(X @ w + b)
    eps = 1e-15
    loss = -y * np.log(f + eps) - (1 - y) * np.log(1 - f + eps)
    return np.mean(loss) + (lam / (2 * len(y))) * np.sum(w ** 2)


def gradient_descent(X, y, w, b, alpha, iterations, lam=0.0):
    """Batch gradient descent, simultaneous update (videos 6-7)."""
    m = len(y)
    history = []
    for _ in range(iterations):
        err = sigmoid(X @ w + b) - y            # f(x^i) - y^i
        dj_dw = (X.T @ err) / m + (lam / m) * w  # + (lambda/m) w_j
        dj_db = np.mean(err)                     # b is not regularized
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b
        history.append(compute_cost(w, b, X, y, lam))
    return w, b, history


# ---------- 3. Gradient descent from scratch (videos 5-6) ----------
w, b, history = gradient_descent(X_scaled, y, np.zeros(2), 0.0,
                                 alpha=0.5, iterations=1000)
print("\n3. Gradient descent (alpha=0.5, 1000 iterations, w,b start at 0)")
for it in [0, 9, 99, 499, 999]:
    print(f"   iteration {it + 1:4d}: J = {history[it]:.4f}")
print(f"   final w = {np.round(w, 3)}, b = {b:.3f}")

pred = (sigmoid(X_scaled @ w + b) >= 0.5).astype(int)
acc = np.mean(pred == y)
print(f"   training accuracy = {acc:.3f}")

# A new patient: tumor size 3.8, age 52.
patient = (np.array([3.8, 52.0]) - mu) / sigma
p = sigmoid(patient @ w + b)
print(f"   new patient (size 3.8, age 52): f(x) = {p:.3f} "
      f"-> {p * 100:.0f}% chance malignant, predict y = {int(p >= 0.5)}")


# ---------- 4. Same thing with scikit-learn (video 6 mentions it) ----------
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(C=1e6, max_iter=1000).fit(X_scaled, y)
print("\n4. scikit-learn LogisticRegression on the same data")
print(f"   w = {np.round(clf.coef_[0], 3)}, b = {clf.intercept_[0]:.3f}")
print(f"   training accuracy = {clf.score(X_scaled, y):.3f}")


# ---------- 5. Regularization shrinks w (video 7) ----------
print("\n5. Regularization: larger lambda -> smaller weights")
for lam in [0.0, 1.0, 10.0, 100.0]:
    w_l, b_l, _ = gradient_descent(X_scaled, y, np.zeros(2), 0.0,
                                   alpha=0.5, iterations=1000, lam=lam)
    acc_l = np.mean((sigmoid(X_scaled @ w_l + b_l) >= 0.5) == y)
    print(f"   lambda = {lam:6.1f}: |w| = {np.linalg.norm(w_l):.3f}, "
          f"training accuracy = {acc_l:.3f}")
