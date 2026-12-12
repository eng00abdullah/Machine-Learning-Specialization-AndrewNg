# Week 01 - Unsupervised Learning
# (Course 3: Unsupervised Learning, Recommenders, Reinforcement Learning)
# K-means from scratch with distortion printed every iteration (videos 3-5),
# the elbow method for choosing K (video 7), and a Gaussian anomaly
# detector with epsilon chosen by F1 on a cross validation set
# (videos 9-11).
# Run: ~/venvs/ml/bin/python week01_code.py
# Needs: pip install numpy scikit-learn

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import f1_score, precision_score, recall_score

rng = np.random.default_rng(7)

# ---------- 1. K-means from scratch (videos 3-5) ----------
# 150 unlabeled points in 3 groups; K = 3. Centroids start at 3 random
# training examples (video 6 initialization).
X, _ = make_blobs(n_samples=150, centers=[(2, 7), (7, 3), (7.5, 8)],
                  cluster_std=1.0, random_state=11)
K = 3
centroids = X[rng.choice(len(X), K, replace=False)].copy()

print("K-means from scratch, K =", K)
prev_J = None
for it in range(1, 21):
    # assign step: c^(i) = index of closest centroid (squared distance)
    d = ((X[:, None, :] - centroids[None]) ** 2).sum(axis=2)
    labels = d.argmin(axis=1)
    # distortion J: average squared distance to the assigned centroid
    J = d[np.arange(len(X)), labels].mean()
    sizes = [int((labels == c).sum()) for c in range(K)]
    print(f"  iteration {it}: distortion J = {J:.4f}, cluster sizes {sizes}")
    # move step: mu_k = mean of points assigned to cluster k
    new = np.array([X[labels == c].mean(axis=0) for c in range(K)])
    if np.allclose(new, centroids):
        print("  converged: assignments and centroids stopped changing")
        centroids = new
        break
    centroids = new
    if prev_J is not None:
        assert J <= prev_J + 1e-9, "distortion went up: bug!"
    prev_J = J
print("final centroids:\n", np.round(centroids, 2))

# ---------- 2. Elbow method (video 7) ----------
# Same data, K from 1 to 8, best of 20 random restarts each (video 6).
print("\nElbow method (best distortion over 20 restarts):")
for K in range(1, 9):
    best = np.inf
    for _ in range(20):
        cents = X[rng.choice(len(X), K, replace=False)].copy()
        for _ in range(50):
            d = ((X[:, None, :] - cents[None]) ** 2).sum(axis=2)
            labels = d.argmin(axis=1)
            new = np.array([X[labels == c].mean(axis=0)
                            if (labels == c).any() else cents[c]
                            for c in range(K)])
            if np.allclose(new, cents):
                break
            cents = new
        d = ((X[:, None, :] - cents[None]) ** 2).sum(axis=2)
        J = d[np.arange(len(X)), d.argmin(axis=1)].mean()
        best = min(best, J)
    print(f"  K = {K}: J = {best:.4f}")
print("J drops fast until K = 3, then flattens: the elbow is at K = 3.")

# ---------- 3. Gaussian anomaly detection (videos 9-11) ----------
# Aircraft-engine style data: x1 = heat, x2 = vibration.
# Normal engines: mu = [5, 3], sigma = [2, 1] (the video 10 example).
def make_engines(n, seed):
    r = np.random.default_rng(seed)
    return r.normal(loc=[5, 3], scale=[2, 1], size=(n, 2))


def make_anomalies(n, seed):
    r = np.random.default_rng(seed)
    # engines that run far too hot or barely vibrate, etc.
    return r.normal(loc=[10.5, 0.0], scale=[1.0, 0.5], size=(n, 2))


X_train = make_engines(6000, 1)                       # assumed normal
X_cv = np.vstack([make_engines(2000, 2), make_anomalies(10, 3)])
y_cv = np.array([0] * 2000 + [1] * 10)
X_test = np.vstack([make_engines(2000, 4), make_anomalies(10, 5)])
y_test = np.array([0] * 2000 + [1] * 10)

# fit mu_j, sigma^2_j per feature on the training set (1/m formulas)
mu = X_train.mean(axis=0)
var = X_train.var(axis=0)
print("\nGaussian anomaly detection")
print(f"  fitted mu = {np.round(mu, 3)}, sigma = {np.round(np.sqrt(var), 3)}"
      "  (true mu = [5, 3], sigma = [2, 1])")


def p_of_x(X):
    # p(x) = product over features of the 1-D Gaussian densities
    dens = np.exp(-(X - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    return dens.prod(axis=1)


# choose epsilon on the CV set by best F1 (skewed data: not accuracy)
p_cv = p_of_x(X_cv)
best_eps, best_f1 = None, -1
for eps in np.quantile(p_cv, np.linspace(0, 0.05, 2000)):
    f1 = f1_score(y_cv, (p_cv < eps).astype(int), zero_division=0)
    if f1 > best_f1:
        best_eps, best_f1 = eps, f1
pred_cv = (p_cv < best_eps).astype(int)
print(f"  best epsilon on CV = {best_eps:.6f}")
print(f"  CV:   precision = {precision_score(y_cv, pred_cv):.3f}, "
      f"recall = {recall_score(y_cv, pred_cv):.3f}, F1 = {best_f1:.3f}")

p_test = p_of_x(X_test)
pred_test = (p_test < best_eps).astype(int)
print(f"  test: precision = {precision_score(y_test, pred_test):.3f}, "
      f"recall = {recall_score(y_test, pred_test):.3f}, "
      f"F1 = {f1_score(y_test, pred_test):.3f}")
print(f"  test anomalies caught: {int(pred_test[y_test == 1].sum())}/10, "
      f"good engines wrongly flagged: {int(pred_test[y_test == 0].sum())}/2000")

# the two worked examples from video 10 (epsilon = 0.02 there)
for name, x in [("x_test(1) near the center", np.array([[5.0, 3.0]])),
                ("x_test(2) at x1=8, x2=0.5", np.array([[8.0, 0.5]]))]:
    print(f"  {name}: p(x) = {p_of_x(x)[0]:.4f}")
