# Week 01 - Introduction to Machine Learning
# Linear regression with gradient descent, implemented from scratch
# the way the videos build it (videos 9-20).
# Run: ~/venvs/ml/bin/python week01_code.py
# Needs: pip install numpy scikit-learn

import numpy as np

rng = np.random.default_rng(0)

# ---------- 1. Cost function intuition example (video 12) ----------
# Training set (1,1), (2,2), (3,3), simplified model f(x) = w * x.
print("1. Cost J(w) for f(x) = wx on (1,1), (2,2), (3,3)")
x_small = np.array([1.0, 2.0, 3.0])
y_small = np.array([1.0, 2.0, 3.0])
for w in [1.0, 0.5, 0.0, -0.5]:
    j = np.sum((w * x_small - y_small) ** 2) / (2 * len(x_small))
    print(f"   w = {w:+.1f} -> J(w) = {j:.2f}")


# ---------- 2. Housing data (videos 9-10) ----------
# Synthetic Portland-style data: size in square feet, price in $1000s.
# 47 training examples, like the video.
sizes = rng.uniform(600, 3500, 47)
prices = 0.15 * sizes + 50 + rng.normal(0, 45, 47)
m = len(sizes)
print(f"\n2. Housing training set: m = {m} examples")
print(f"   first example: size = {sizes[0]:.0f} sq ft, price = ${prices[0]:.0f}k")


def compute_cost(w, b, x, y):
    """Squared error cost J(w, b) = 1/(2m) * sum((f(x^i) - y^i)^2)."""
    return np.sum((w * x + b - y) ** 2) / (2 * len(x))


# Scale size to thousands of square feet so plain gradient descent
# with a single learning rate behaves well.
x = sizes / 1000.0
y = prices

print(f"   cost at w=0, b=0: J = {compute_cost(0, 0, x, y):.1f}")


# ---------- 3. Gradient descent from scratch (videos 15-19) ----------
def gradient_descent(x, y, w, b, alpha, iterations):
    """Batch gradient descent with simultaneous update of w and b."""
    history = []
    for i in range(iterations):
        err = w * x + b - y
        dj_dw = np.mean(err * x)   # (1/m) sum((f(x^i)-y^i) * x^i)
        dj_db = np.mean(err)       # (1/m) sum(f(x^i)-y^i)
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b      # simultaneous update
        if i % 200 == 0 or i == iterations - 1:
            history.append((i, compute_cost(w, b, x, y)))
    return w, b, history


w, b, history = gradient_descent(x, y, w=0.0, b=0.0, alpha=0.1,
                                 iterations=2000)
print("\n3. Batch gradient descent (alpha = 0.1, start w=0, b=0)")
for i, j in history:
    print(f"   iteration {i:4d}: J = {j:.3g}")
print(f"   final parameters: w = {w:.2f} (per 1000 sq ft), b = {b:.1f}")
print(f"   as f(x) with x in sq ft: w = {w / 1000:.4f}, b = {b:.1f}")

pred_1250 = w * 1.250 + b
print(f"   prediction for a 1250 sq ft house: ${pred_1250:.0f}k")


# ---------- 4. Check against sklearn (video 9's best-fit line) ----------
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit(x.reshape(-1, 1), y)
print("\n4. sklearn LinearRegression on the same data")
print(f"   w = {model.coef_[0]:.2f}, b = {model.intercept_:.1f}, "
      f"prediction at 1250 sq ft = ${model.predict([[1.25]])[0]:.0f}k")
print("   gradient descent lands on (almost) the same line: "
      "the cost function is convex, one global minimum.")

# ---------- 5. Learning rate matters (video 18) ----------
print("\n5. Same gradient descent, different learning rates")
for alpha, iters in [(0.001, 2000), (0.1, 2000), (2.5, 15)]:
    w_a, b_a, _ = gradient_descent(x, y, 0.0, 0.0, alpha, iters)
    j = compute_cost(w_a, b_a, x, y)
    print(f"   alpha = {alpha:<6} after {iters} iterations: J = {j:.3g}")
print("   too small = still far from the minimum; "
      "too large = overshoots and diverges.")
