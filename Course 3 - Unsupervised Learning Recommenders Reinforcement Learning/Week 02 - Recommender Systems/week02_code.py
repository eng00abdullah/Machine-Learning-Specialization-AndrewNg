# Week 02 - Recommender Systems
# (Course 3: Unsupervised Learning, Recommenders, Reinforcement Learning)
# Collaborative filtering from scratch with NumPy: learn movie features X,
# user parameters W and biases b by gradient descent on a generated
# ratings matrix, with mean normalization (videos 3 and 5). Then PCA via
# SVD on generated data, variance explained per component (videos 13-15).
# TensorFlow is not installed here, so the Keras versions from videos 6
# and 12 are shown in the notes only; this file is the NumPy equivalent.
# Run: ~/venvs/ml/bin/python week02_code.py
# Needs: pip install numpy

import numpy as np

rng = np.random.default_rng(3)

# ---------- 1. Collaborative filtering from scratch (videos 3, 5) ----------
# Generated ratings: 40 movies, 25 users, each movie/user has 5 hidden
# features; true rating = x . w + movie bias, clipped to 0..5.
# Only ~40% of entries are observed (r(i,j) = 1).
n_m, n_u, n = 40, 25, 5
X_true = rng.normal(0, 1, (n_m, n))
W_true = rng.normal(0, 1, (n_u, n))
movie_bias = rng.normal(2.5, 0.5, n_m)
Y_full = np.clip(X_true @ W_true.T / np.sqrt(n) + movie_bias[:, None]
                 + rng.normal(0, 0.25, (n_m, n_u)), 0, 5)
R = (rng.random((n_m, n_u)) < 0.4).astype(float)  # r(i,j)
Y = Y_full * R

# Mean normalization (video 5): mu_i = average observed rating of movie i;
# train on Y - mu, add mu back when predicting. A user who rated nothing
# then gets predicted the movie averages instead of all zeros.
counts = R.sum(axis=1)
mu = np.where(counts > 0, Y.sum(axis=1) / np.maximum(counts, 1), 0.0)
Y_norm = (Y - mu[:, None]) * R

# Parameters: X (movies x n), W (users x n), b (users). Small random init.
X = rng.normal(0, 0.5, (n_m, n))
W = rng.normal(0, 0.5, (n_u, n))
b = np.zeros(n_u)
lam = 1.0        # regularization strength (both X and W, as in video 3)
alpha = 0.02     # learning rate
epochs = 3000


def cost(X, W, b):
    err = (X @ W.T + b[None, :] - Y_norm) * R
    return (0.5 * (err ** 2).sum()
            + 0.5 * lam * ((X ** 2).sum() + (W ** 2).sum()))


print("Collaborative filtering, %d movies x %d users, %d features, "
      "%d observed ratings" % (n_m, n_u, n, int(R.sum())))
print("  cost before training: %.2f" % cost(X, W, b))
for epoch in range(epochs):
    err = (X @ W.T + b[None, :] - Y_norm) * R   # only where r(i,j) = 1
    grad_X = err @ W + lam * X
    grad_W = err.T @ X + lam * W
    grad_b = err.sum(axis=0)
    X -= alpha * grad_X
    W -= alpha * grad_W
    b -= alpha * grad_b
print("  cost after %d epochs: %.2f" % (epochs, cost(X, W, b)))

pred = X @ W.T + b[None, :] + mu[:, None]       # add the means back
obs = R.astype(bool)
rmse_train = np.sqrt(((pred - Y_full)[obs] ** 2).mean())
rmse_held = np.sqrt(((pred - Y_full)[~obs] ** 2).mean())
print("  RMSE on observed ratings:   %.3f stars" % rmse_train)
print("  RMSE on unobserved ratings: %.3f stars (the real test)"
      % rmse_held)
print("  example predictions for user 0 (movies not yet rated):")
shown = 0
for i in range(n_m):
    if R[i, 0] == 0 and shown < 3:
        print("    movie %d: predicted %.2f stars (true %.2f)"
              % (i, pred[i, 0], Y_full[i, 0]))
        shown += 1
print("  a brand-new user who rated nothing gets w = 0, b = 0, so the")
print("  prediction is just mu_i, e.g. movie averages %.2f, %.2f, %.2f"
      % (mu[0], mu[1], mu[2]))

# ---------- 2. PCA via SVD (videos 13-15) ----------
# 500 examples, 10 features, but the data really lives near a 3-D subspace.
m = 500
Z = rng.normal(0, 1, (m, 3))
A = rng.normal(0, 1, (3, 10))
X_pca = Z @ A + 0.3 * rng.normal(0, 1, (m, 10))

# Step 1 (video 14): mean normalization, then SVD of the covariance.
X_norm = X_pca - X_pca.mean(axis=0)
U, S, Vt = np.linalg.svd((X_norm.T @ X_norm) / m)
var_explained = S / S.sum()
print("\nPCA on %d examples x 10 features (true subspace: 3-D)" % m)
cum = 0.0
for k in range(10):
    cum += var_explained[k]
    print("  K = %d: variance retained %.2f%% (cumulative %.2f%%)"
          % (k + 1, 100 * var_explained[k], 100 * cum))
K99 = int(np.argmax(np.cumsum(var_explained) >= 0.99)) + 1
print("  smallest K keeping >= 99%% of variance: K = %d" % K99)

# Project to K = 3 and reconstruct; measure the projection error.
U_reduce = U[:, :3]
Z_proj = X_norm @ U_reduce                 # z = U_reduce^T x
X_approx = Z_proj @ U_reduce.T
proj_err = ((X_norm - X_approx) ** 2).sum() / (X_norm ** 2).sum()
print("  K = 3 projection error ratio: %.4f (%.2f%% of variance kept)"
      % (proj_err, 100 * (1 - proj_err)))
