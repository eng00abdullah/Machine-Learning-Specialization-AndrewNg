# Generates the charts shown in the Week 02 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)
os.makedirs("Charts", exist_ok=True)

# ---------- 1. Video 3: vectorization, sequential vs parallel ----------
fig, axes = plt.subplots(2, 1, figsize=(7, 3.6))
for ax in axes:
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
# for loop: 16 boxes one after another in time
for j in range(16):
    axes[0].add_patch(FancyBboxPatch((j + 0.05, 0.7), 0.9, 0.9,
                                     boxstyle="round,pad=0.02",
                                     facecolor="tab:orange", alpha=0.75))
    axes[0].text(j + 0.5, 1.15, str(j), ha="center", va="center", fontsize=8)
axes[0].set_title("For loop: 16 multiplications, one after another (16 time steps)",
                  fontsize=10, loc="left")
axes[0].annotate("", xy=(15.9, 0.35), xytext=(0.1, 0.35),
                 arrowprops=dict(arrowstyle="->", color="gray"))
axes[0].text(8, 0.02, "time", ha="center", fontsize=8, color="gray")
# vectorized: all at once
for j in range(16):
    axes[1].add_patch(FancyBboxPatch((j + 0.05, 0.7), 0.9, 0.9,
                                     boxstyle="round,pad=0.02",
                                     facecolor="tab:green", alpha=0.75))
    axes[1].text(j + 0.5, 1.15, str(j), ha="center", va="center", fontsize=8)
axes[1].set_title("Vectorized np.dot(w, x): all 16 multiplications in parallel (1 step)",
                  fontsize=10, loc="left")
fig.tight_layout()
fig.savefig("Charts/chart-vectorization.png")
plt.close(fig)

# ---------- 2. Video 5: feature scaling contours ----------
# Cost bowl for two features with very different scales.
def bowl(w1, w2, a, b):
    return a * (w1 - 0.1) ** 2 + b * (w2 - 50) ** 2

fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8))
# unscaled: w1 in [0,1], w2 in [10,100], tall skinny ellipses
W1, W2 = np.meshgrid(np.linspace(-0.1, 0.35, 200), np.linspace(5, 95, 200))
J = 40000 * (W1 - 0.1) ** 2 + 1.0 * (W2 - 50) ** 2
axes[0].contour(W1, W2, J, levels=12, colors="tab:blue", linewidths=0.8)
# zigzag path
zx = [0.32, 0.02, 0.30, 0.04, 0.26, 0.06, 0.20, 0.08, 0.15, 0.10]
zy = [88, 80, 72, 65, 60, 56, 53, 51.5, 50.5, 50]
axes[0].plot(zx, zy, "o-", color="tab:red", ms=3, lw=1.2)
axes[0].plot([0.1], [50], "*", color="black", ms=13)
axes[0].set_xlabel("w1 (size in sq ft, range 300-2000)")
axes[0].set_ylabel("w2 (bedrooms, range 0-5)")
axes[0].set_title("Unscaled: tall skinny contours,\nGD bounces back and forth", fontsize=10)
# scaled: circular contours, direct path
W1s, W2s = np.meshgrid(np.linspace(-1.6, 1.6, 200), np.linspace(-1.6, 1.6, 200))
Js = W1s ** 2 + W2s ** 2
axes[1].contour(W1s, W2s, Js, levels=10, colors="tab:blue", linewidths=0.8)
px = [1.3, 0.85, 0.5, 0.25, 0.08, 0.0]
py = [1.25, 0.8, 0.45, 0.2, 0.06, 0.0]
axes[1].plot(px, py, "o-", color="tab:red", ms=3, lw=1.2)
axes[1].plot([0], [0], "*", color="black", ms=13)
axes[1].set_xlabel("w1 (scaled x1, range 0-1)")
axes[1].set_ylabel("w2 (scaled x2, range 0-1)")
axes[1].set_title("Scaled: round contours,\nGD goes almost straight", fontsize=10)
axes[1].set_aspect("equal")
fig.tight_layout()
fig.savefig("Charts/chart-feature-scaling-contours.png")
plt.close(fig)

# ---------- 3. Video 6: scaling methods on the same data ----------
m = 60
size = rng.uniform(300, 2000, m)
bed = rng.integers(0, 6, m).astype(float)
mu1, mu2 = 600, 2.3          # video's example means
sd1, sd2 = 450, 1.4          # video's example std devs
fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.4))
axes[0].scatter(size, bed, s=18, color="tab:blue")
axes[0].set_xlabel("x1 size (sq ft)")
axes[0].set_ylabel("x2 bedrooms")
axes[0].set_title("Original\nx1: 300-2000, x2: 0-5", fontsize=10)
axes[1].scatter((size - mu1) / (2000 - 300), (bed - mu2) / 5, s=18,
                color="tab:green")
axes[1].axhline(0, color="gray", lw=0.7)
axes[1].axvline(0, color="gray", lw=0.7)
axes[1].set_xlabel("x1 mean-normalized")
axes[1].set_ylabel("x2 mean-normalized")
axes[1].set_title("Mean normalization\ncentered at 0, about -1 to 1", fontsize=10)
axes[2].scatter((size - mu1) / sd1, (bed - mu2) / sd2, s=18, color="tab:purple")
axes[2].axhline(0, color="gray", lw=0.7)
axes[2].axvline(0, color="gray", lw=0.7)
axes[2].set_xlabel("x1 z-score")
axes[2].set_ylabel("x2 z-score")
axes[2].set_title("Z-score normalization\n(x - mu) / sigma", fontsize=10)
fig.tight_layout()
fig.savefig("Charts/chart-scaling-methods.png")
plt.close(fig)

# ---------- shared: a small GD run for learning-curve charts ----------
def gd_costs(alpha, iters=400):
    # 1-feature problem, cost J(w) = (w-3)^2 style bowl via real data
    x = rng.uniform(0, 10, 50)
    y = 3 * x + 5 + rng.normal(0, 2, 50)
    w, b = 0.0, 0.0
    costs = []
    for _ in range(iters):
        err = w * x + b - y
        costs.append(np.sum(err ** 2) / (2 * len(x)))
        dj_dw = np.sum(err * x) / len(x)
        dj_db = np.sum(err) / len(x)
        w, b = w - alpha * dj_dw, b - alpha * dj_db
        if not np.isfinite(w) or abs(w) > 1e6:
            break
    return np.array(costs)

# ---------- 4. Video 7: learning curve, convergence ----------
costs = gd_costs(0.01, 400)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(np.arange(1, len(costs) + 1), costs, color="tab:blue", lw=1.8)
for it in (100, 200):
    ax.plot([it], [costs[it - 1]], "o", color="tab:red", ms=6)
    ax.annotate(f"after {it} iterations", (it, costs[it - 1]),
                textcoords="offset points", xytext=(8, 8), fontsize=9)
ax.axvspan(300, 400, color="tab:green", alpha=0.12)
ax.text(350, costs[0] * 0.55, "flattening out:\nconverged", ha="center",
        fontsize=9, color="darkgreen")
ax.set_xlabel("number of iterations")
ax.set_ylabel("cost J(w, b)")
ax.set_title("Learning curve: J should decrease every iteration, then flatten")
fig.tight_layout()
fig.savefig("Charts/chart-learning-curve.png")
plt.close(fig)

# ---------- 5. Video 8: choosing the learning rate ----------
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
for alpha, lab, col in [(0.001, "alpha = 0.001 (too small, slow)", "tab:orange"),
                        (0.01, "alpha = 0.01 (good)", "tab:green"),
                        (0.03, "alpha = 0.03 (faster, still ok)", "tab:blue")]:
    c = gd_costs(alpha, 200)
    axes[0].plot(np.arange(1, len(c) + 1), c, lw=1.6, label=lab, color=col)
axes[0].set_xlabel("number of iterations")
axes[0].set_ylabel("cost J")
axes[0].set_title("Try alphas x3 apart, pick the\nlargest that still decreases smoothly", fontsize=10)
axes[0].legend(fontsize=8)
# too large: cost oscillates / increases (schematic of the video's picture)
its = np.arange(1, 16)
osc = 60 + 45 * np.abs(np.sin(its * 1.1)) * (1 + its * 0.06)
axes[1].plot(its, osc, "o-", color="tab:red", lw=1.6, ms=4,
             label="alpha too large: J goes up and down")
axes[1].plot(its, 40 + its ** 1.7, "s-", color="darkred", lw=1.6, ms=4,
             label="J always increases: alpha too large\nor a bug (e.g. + instead of -)")
axes[1].set_xlabel("number of iterations")
axes[1].set_ylabel("cost J")
axes[1].set_title("Warning signs", fontsize=10)
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-learning-rate-choice.png")
plt.close(fig)

# ---------- 6. Video 10: polynomial regression fits ----------
x = np.sort(rng.uniform(0.5, 10, 25))
y = 60 + 55 * np.sqrt(x) + rng.normal(0, 12, len(x))   # price flattening out
xs = np.linspace(0.3, 13, 200)
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
for ax, deg, ttl in zip(axes, [1, 2, 3],
                        ["Linear: straight line,\nmisses the flattening",
                         "Quadratic x, x^2:\nbetter, but comes back down",
                         "Cubic x, x^2, x^3:\ncomes back up"]):
    coef = np.polyfit(x, y, deg)
    ax.scatter(x, y, s=20, color="tab:blue")
    ax.plot(xs, np.polyval(coef, xs), color="tab:red", lw=1.8)
    ax.set_xlabel("size (1000 sq ft)")
    ax.set_title(ttl, fontsize=10)
    ax.set_ylim(40, 320)
axes[0].set_ylabel("price ($1000s)")
fig.tight_layout()
fig.savefig("Charts/chart-polynomial-fits.png")
plt.close(fig)

# ---------- 7. Video 11: underfit / just right / overfit (regression) ----------
x5 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y5 = np.array([160.0, 240.0, 300.0, 305.0, 350.0])   # flattening prices
xs = np.linspace(0.5, 5.8, 300)
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
for ax, deg, ttl in zip(axes, [1, 2, 4],
                        ["Underfit (high bias)\nlinear, misses the pattern",
                         "Just right\nquadratic x, x^2",
                         "Overfit (high variance)\n4th order, through all 5 points"]):
    coef = np.polyfit(x5, y5, deg)
    ax.scatter(x5, y5, s=45, color="tab:blue", zorder=3)
    ax.plot(xs, np.polyval(coef, xs), color="tab:red", lw=1.8)
    ax.set_xlabel("size")
    ax.set_title(ttl, fontsize=10)
    ax.set_ylim(100, 480)
axes[0].set_ylabel("price")
fig.tight_layout()
fig.savefig("Charts/chart-overfitting.png")
plt.close(fig)

# ---------- 8. Video 11: classification decision boundaries ----------
n = 45
# benign cluster lower-left, malignant upper-right, some overlap
ben = rng.normal([2.6, 2.6], 1.15, (n, 2))
mal = rng.normal([5.4, 5.2], 1.15, (n, 2))
gx, gy = np.meshgrid(np.linspace(0, 8, 300), np.linspace(0, 8, 300))
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
boundaries = [
    (gx + gy - 8, "Underfit (high bias)\nstraight line boundary"),
    ((gx - 4) ** 2 / 9 + (gy - 4) ** 2 / 7 - 1,
     "Just right\nellipse-like boundary"),
    ((gx - 4) ** 2 / 9 + (gy - 4) ** 2 / 7 - 1
     + 0.55 * np.sin(2.2 * gx) * np.cos(2.0 * gy),
     "Overfit (high variance)\nwiggly boundary, fits every point"),
]
for ax, (Z, ttl) in zip(axes, boundaries):
    ax.contour(gx, gy, Z, levels=[0], colors="tab:red", linewidths=1.8)
    ax.scatter(ben[:, 0], ben[:, 1], marker="o", facecolors="none",
               edgecolors="tab:blue", s=42, label="benign (y=0)")
    ax.scatter(mal[:, 0], mal[:, 1], marker="x", color="tab:red", s=42,
               label="malignant (y=1)")
    ax.set_xlabel("x1 tumor size")
    ax.set_title(ttl, fontsize=10)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
axes[0].set_ylabel("x2 age")
axes[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("Charts/chart-classification-overfit.png")
plt.close(fig)

# ---------- 9. Video 13: effect of lambda ----------
# 4th-order polynomial on the 5-point data, ridge-style shrinkage
def ridge_poly(x, y, deg, lam):
    X = np.vander(x, deg + 1, increasing=True)
    A = X.T @ X + lam * np.diag([0] + [1] * deg)   # do not penalize b
    return np.linalg.solve(A, X.T @ y)

fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
for ax, lam, ttl in zip(axes, [0.0, 1.0, 1e6],
                        ["lambda = 0\nno regularization, overfits",
                         "lambda just right\nsmooth, simpler curve",
                         "lambda = 10^10 (huge)\nw ~ 0, flat line, underfits"]):
    coef = ridge_poly(x5, y5, 4, lam)
    Xp = np.vander(xs, 5, increasing=True)
    ax.scatter(x5, y5, s=45, color="tab:blue", zorder=3)
    ax.plot(xs, Xp @ coef, color="tab:red", lw=1.8)
    ax.set_xlabel("size")
    ax.set_title(ttl, fontsize=10)
    ax.set_ylim(100, 480)
axes[0].set_ylabel("price")
fig.tight_layout()
fig.savefig("Charts/chart-regularization-lambda.png")
plt.close(fig)

print("charts done:", sorted(os.listdir("Charts")))
