# Week 02 code: multiple linear regression with vectorization,
# feature scaling, polynomial features, and L2 regularization.
# Run: ~/venvs/ml/bin/python week02_code.py

import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------
# 1. Multiple linear regression, vectorized (videos 1-4)
#    House price from size, bedrooms, floors, age.
#    True model is the video's example: 0.1, 4, 10, -2, b = 80.
# ---------------------------------------------------------------
m = 100
size = rng.uniform(300, 2000, m)          # x1: 300-2000 sq ft
bedrooms = rng.integers(0, 6, m)          # x2: 0-5
floors = rng.integers(1, 4, m)            # x3: 1-3
age = rng.uniform(0, 60, m)               # x4: 0-60 years
X = np.column_stack([size, bedrooms, floors, age]).astype(float)
w_true = np.array([0.1, 4.0, 10.0, -2.0])
b_true = 80.0
y = X @ w_true + b_true + rng.normal(0, 15, m)   # price in $1000s


def compute_cost(X, y, w, b, lam=0.0):
    m = len(y)
    err = X @ w + b - y
    return np.sum(err ** 2) / (2 * m) + lam * np.sum(w ** 2) / (2 * m)


def gradient_descent(X, y, w, b, alpha, iterations, lam=0.0):
    """Vectorized batch gradient descent. Returns w, b, cost history."""
    m = len(y)
    costs = []
    for _ in range(iterations):
        err = X @ w + b - y
        dj_dw = X.T @ err / m + (lam / m) * w   # regularization term
        dj_db = np.sum(err) / m                 # b is not regularized
        w = w - alpha * dj_dw                   # simultaneous update:
        b = b - alpha * dj_db                   # both from old w, b
        costs.append(compute_cost(X, y, w, b, lam))
    return w, b, costs


# Prediction the non-vectorized way vs np.dot (video 2): same answer.
w_demo = np.array([0.1, 4.0, 10.0, -2.0])
x_demo = np.array([2000.0, 5.0, 2.0, 10.0])
f_loop = 0.0
for j in range(len(w_demo)):
    f_loop += w_demo[j] * x_demo[j]
f_loop += 80.0
f_dot = np.dot(w_demo, x_demo) + 80.0
print("1. Vectorization: for-loop prediction =", f_loop,
      " np.dot prediction =", f_dot)

# ---------------------------------------------------------------
# 2. Feature scaling (videos 5-6): z-score normalization.
#    Unscaled features make GD crawl; scaled features converge fast.
# ---------------------------------------------------------------
mu = X.mean(axis=0)
sigma = X.std(axis=0)
X_scaled = (X - mu) / sigma
print("\n2. Feature ranges before scaling: min", X.min(axis=0).round(1),
      "max", X.max(axis=0).round(1))
print("   Feature ranges after z-score:  min", X_scaled.min(axis=0).round(2),
      "max", X_scaled.max(axis=0).round(2))

# Unscaled features force a tiny alpha, and even then GD crawls.
# The same alpha = 0.1 that works after scaling diverges before it.
w0, b0 = np.zeros(4), 0.0
_, _, costs_unscaled = gradient_descent(X, y, w0.copy(), b0, 1e-7, 500)
w_s, b_s, costs_scaled = gradient_descent(X_scaled, y, w0.copy(), b0, 0.1, 500)
print("   Cost after 500 iterations, unscaled (alpha=1e-7):",
      round(costs_unscaled[-1], 1))
print("   Cost after 500 iterations, z-score scaled (alpha=0.1):",
      round(costs_scaled[-1], 1))
print("   Learned w (scaled space):", w_s.round(2), " b:", round(b_s, 1))

# Convert back to original units to compare with the true parameters.
w_orig = w_s / sigma
b_orig = b_s - np.sum(w_s * mu / sigma)
print("   Converted back: w =", w_orig.round(3), " b =", round(b_orig, 1))
print("   True parameters: w =", w_true, " b =", b_true)

# Mean normalization (video 6) for comparison: (x - mu) / (max - min).
X_mean_norm = (X - mu) / (X.max(axis=0) - X.min(axis=0))
print("   Mean-normalized ranges: min", X_mean_norm.min(axis=0).round(2),
      "max", X_mean_norm.max(axis=0).round(2))

# ---------------------------------------------------------------
# 3. Polynomial regression + regularization (videos 10, 11, 13, 14)
#    5 houses, price flattening with size. 4th-order polynomial
#    overfits; lambda shrinks the weights back to a smooth curve.
# ---------------------------------------------------------------
x5 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y5 = np.array([160.0, 240.0, 300.0, 305.0, 350.0])
X_poly = np.column_stack([x5, x5 ** 2, x5 ** 3, x5 ** 4])
# scale polynomial features too (video 10: x^2 and x^3 ranges explode)
mu_p, sigma_p = X_poly.mean(axis=0), X_poly.std(axis=0)
X_poly_s = (X_poly - mu_p) / sigma_p

print("\n3. 4th-order polynomial on 5 houses, effect of lambda:")
for lam in [0.0, 0.1, 1.0, 10.0]:
    # alpha must shrink as lambda grows, or the (1 - alpha*lambda/m)
    # shrink factor overshoots and gradient descent diverges.
    w_l, b_l, _ = gradient_descent(X_poly_s, y5, np.zeros(4), 0.0,
                                   0.05, 30000, lam=lam)
    train_mse = np.mean((X_poly_s @ w_l + b_l - y5) ** 2)
    print(f"   lambda = {lam:>7}: ||w|| = {np.linalg.norm(w_l):8.2f}, "
          f"train MSE = {train_mse:9.2f}, b = {b_l:7.1f}")
print("   lambda = 0 needs huge weights to chase every point (overfit);")
print("   bigger lambda shrinks w toward 0 and the curve toward flat.")

# ---------------------------------------------------------------
# 4. Sanity check against scikit-learn (video 10 mentions it)
# ---------------------------------------------------------------
from sklearn.linear_model import LinearRegression, Ridge

lr = LinearRegression().fit(X, y)
print("\n4. sklearn LinearRegression: w =", lr.coef_.round(3),
      " b =", round(lr.intercept_, 1))
ridge = Ridge(alpha=10.0).fit(X_poly_s, y5)
print("   sklearn Ridge(alpha=10) on polynomial features: ||w|| =",
      round(float(np.linalg.norm(ridge.coef_)), 2))
