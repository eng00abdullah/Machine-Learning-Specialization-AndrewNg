# Generates the charts shown in the Week 03 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)
os.makedirs("Charts", exist_ok=True)

# Synthetic tumor-size style data used in several charts:
# x = tumor size, y = 0 benign / 1 malignant.
benign_x = rng.normal(2.0, 0.7, 22)
malignant_x = rng.normal(4.4, 0.8, 22)
tumor_x = np.concatenate([benign_x, malignant_x])
tumor_y = np.array([0] * 22 + [1] * 22)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------- 1. Video 1: linear regression breaks with one far example ----------
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
demo_x = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6])
demo_y = np.array([0] * 6 + [1] * 6)
for ax, extra, title in [
    (axes[0], False, "Linear fit, threshold 0.5: looks fine"),
    (axes[1], True, "One far malignant example added: boundary shifts"),
]:
    xs, ys = demo_x.copy(), demo_y.copy()
    if extra:
        xs = np.append(xs, 16.0)
        ys = np.append(ys, 1)
    w, b = np.polyfit(xs, ys, 1)
    line_x = np.array([0, 17 if extra else 7])
    ax.scatter(xs[ys == 0], ys[ys == 0], marker="o", facecolors="none",
               edgecolors="tab:blue", s=45, label="benign (y = 0)")
    ax.scatter(xs[ys == 1], ys[ys == 1], marker="x", color="tab:red",
               s=45, label="malignant (y = 1)")
    ax.plot(line_x, w * line_x + b, color="black", lw=1.5,
            label="linear regression fit")
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="threshold 0.5")
    x_cut = (0.5 - b) / w
    ax.axvline(x_cut, color="tab:green", ls=":", lw=1.5,
               label=f"decision boundary x = {x_cut:.1f}")
    ax.set_xlabel("tumor size")
    ax.annotate(f"boundary x = {x_cut:.1f}", (x_cut, 1.22), fontsize=9, color="tab:green", ha="center")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(-0.25, 1.35)
axes[0].set_ylabel("y")
axes[0].legend(fontsize=7, loc="center left")
fig.tight_layout()
fig.savefig("Charts/chart-linear-fails.png")
plt.close(fig)

# ---------- 2. Video 2: sigmoid function g(z) ----------
z = np.linspace(-6, 6, 300)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(z, sigmoid(z), color="tab:blue", lw=2)
ax.axhline(0, color="gray", lw=0.8)
ax.axhline(1, color="gray", lw=0.8, ls="--")
ax.axhline(0.5, color="gray", lw=0.8, ls=":")
ax.axvline(0, color="gray", lw=0.8, ls=":")
ax.scatter([0], [0.5], color="tab:red", zorder=5)
ax.annotate("g(0) = 0.5", (0, 0.5), textcoords="offset points",
            xytext=(10, -14))
ax.annotate("z large: g(z) close to 1", (4.2, sigmoid(4.2)),
            textcoords="offset points", xytext=(-30, 10))
ax.annotate("z very negative: g(z) close to 0", (-4.2, sigmoid(-4.2)),
            textcoords="offset points", xytext=(-10, 12))
ax.set_xlabel("z")
ax.set_ylabel("g(z)")
ax.set_title("Sigmoid function: g(z) = 1 / (1 + e^-z), always between 0 and 1")
fig.tight_layout()
fig.savefig("Charts/chart-sigmoid.png")
plt.close(fig)

# ---------- 3. Video 2: S-shaped curve fitted to tumor data ----------
clf = LogisticRegression(C=1e6).fit(tumor_x.reshape(-1, 1), tumor_y)
xs = np.linspace(0, 7, 300)
probs = clf.predict_proba(xs.reshape(-1, 1))[:, 1]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.scatter(tumor_x[tumor_y == 0], tumor_y[tumor_y == 0], marker="o",
           facecolors="none", edgecolors="tab:blue", s=45,
           label="benign (y = 0)")
ax.scatter(tumor_x[tumor_y == 1], tumor_y[tumor_y == 1], marker="x",
           color="tab:red", s=45, label="malignant (y = 1)")
ax.plot(xs, probs, color="black", lw=2, label="logistic regression f(x)")
# mark a patient where the model outputs about 0.7
x07 = xs[np.argmin(np.abs(probs - 0.7))]
ax.scatter([x07], [0.7], color="tab:green", s=70, zorder=5)
ax.annotate(f"f(x) = 0.7: 70% chance y = 1", (x07, 0.7),
            textcoords="offset points", xytext=(-150, 12))
ax.set_xlabel("tumor size")
ax.set_ylabel("f(x) = P(y = 1 | x)")
ax.set_ylim(-0.15, 1.15)
ax.set_title("Logistic regression fits an S-shaped curve, output in [0, 1]")
ax.legend(fontsize=8, loc="center left")
fig.tight_layout()
fig.savefig("Charts/chart-tumor-scurve.png")
plt.close(fig)

# ---------- 4. Video 3: linear decision boundary x1 + x2 = 3 ----------
n = 45
neg = rng.normal([0.8, 0.8], 0.55, (n, 2))
pos = rng.normal([2.6, 2.6], 0.55, (n, 2))
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(neg[:, 0], neg[:, 1], marker="o", facecolors="none",
           edgecolors="tab:blue", s=45, label="y = 0")
ax.scatter(pos[:, 0], pos[:, 1], marker="x", color="tab:red", s=45,
           label="y = 1")
lx = np.array([-0.5, 3.5])
ax.plot(lx, 3 - lx, color="black", lw=1.8,
        label="decision boundary: x1 + x2 = 3 (z = 0)")
ax.annotate("predict 1\n(w.x + b >= 0)", (2.9, 3.4), fontsize=9)
ax.annotate("predict 0\n(w.x + b < 0)", (-0.3, 0.2), fontsize=9)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Decision boundary with w1 = 1, w2 = 1, b = -3")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-decision-boundary.png")
plt.close(fig)

# ---------- 5. Video 3: circular boundary x1^2 + x2^2 = 1 ----------
ang = rng.uniform(0, 2 * np.pi, 60)
r_in = np.sqrt(rng.uniform(0, 0.75, 60))
inside = np.column_stack([r_in * np.cos(ang), r_in * np.sin(ang)])
ang2 = rng.uniform(0, 2 * np.pi, 60)
r_out = np.sqrt(rng.uniform(1.3, 3.2, 60))
outside = np.column_stack([r_out * np.cos(ang2), r_out * np.sin(ang2)])
theta = np.linspace(0, 2 * np.pi, 300)
fig, ax = plt.subplots(figsize=(6, 4.8))
ax.scatter(inside[:, 0], inside[:, 1], marker="o", facecolors="none",
           edgecolors="tab:blue", s=40, label="y = 0 (inside)")
ax.scatter(outside[:, 0], outside[:, 1], marker="x", color="tab:red",
           s=40, label="y = 1 (outside)")
ax.plot(np.cos(theta), np.sin(theta), color="black", lw=1.8,
        label="decision boundary: x1^2 + x2^2 = 1")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_aspect("equal")
ax.set_title("Polynomial features give a circular decision boundary")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig("Charts/chart-circle-boundary.png")
plt.close(fig)

# ---------- 6. Video 4: logistic loss for y = 1 and y = 0 ----------
f = np.linspace(0.001, 0.999, 400)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
axes[0].plot(f, -np.log(f), color="tab:blue", lw=2)
axes[0].scatter([0.1, 0.5, 0.99], [-np.log(0.1), -np.log(0.5), -np.log(0.99)],
                color="tab:red", zorder=5)
axes[0].annotate("f = 0.1: loss = 2.30", (0.1, -np.log(0.1)),
                 textcoords="offset points", xytext=(8, -4), fontsize=9)
axes[0].annotate("f = 0.5: loss = 0.69", (0.5, -np.log(0.5)),
                 textcoords="offset points", xytext=(8, 6), fontsize=9)
axes[0].set_xlabel("f(x)")
axes[0].set_ylabel("loss")
axes[0].set_title("y = 1: loss = -log(f(x))", fontsize=10)
axes[0].set_ylim(0, 3.2)
axes[1].plot(f, -np.log(1 - f), color="tab:blue", lw=2)
axes[1].scatter([0.01, 0.5, 0.9],
                [-np.log(0.99), -np.log(0.5), -np.log(0.1)],
                color="tab:red", zorder=5)
axes[1].annotate("f = 0.9: loss = 2.30", (0.9, -np.log(0.1)),
                 textcoords="offset points", xytext=(-118, -4), fontsize=9)
axes[1].set_xlabel("f(x)")
axes[1].set_title("y = 0: loss = -log(1 - f(x))", fontsize=10)
fig.tight_layout()
fig.savefig("Charts/chart-logistic-loss.png")
plt.close(fig)

# ---------- 7. Video 4: squared error (non-convex) vs logistic cost (convex) ----------
w = np.linspace(-4, 4, 400)
# schematic shapes: wiggly squared-error cost vs smooth convex logistic cost
sq = 0.35 + 0.28 * np.sin(2.2 * w) ** 2 + 0.05 * (w - 1.2) ** 2
logi = np.logaddexp(0, -1.4 * (w - 0.4)) * 0.55 + 0.08
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
axes[0].plot(w, sq, color="tab:red", lw=2)
axes[0].set_xlabel("w")
axes[0].set_ylabel("J(w)")
axes[0].set_title("Squared error + sigmoid:\nnon-convex, local minima", fontsize=10)
axes[1].plot(w, logi, color="tab:blue", lw=2)
axes[1].set_xlabel("w")
axes[1].set_title("Logistic loss:\nconvex bowl, one global minimum", fontsize=10)
fig.tight_layout()
fig.savefig("Charts/chart-convex-cost.png")
plt.close(fig)

# ---------- 8. Video 7: regularized vs unregularized boundary ----------
n = 60
neg = rng.normal([0, 0], 0.8, (n, 2))
pos = rng.normal([1.6, 1.6], 0.8, (n, 2))
X = np.vstack([neg, pos])
y = np.array([0] * n + [1] * n)
xx, yy = np.meshgrid(np.linspace(-2.5, 4, 300), np.linspace(-2.5, 4, 300))
grid = np.column_stack([xx.ravel(), yy.ravel()])
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4), sharex=True, sharey=True)
for ax, C, title in [
    (axes[0], 1e6, "No regularization (lambda ~ 0):\nboundary chases every point"),
    (axes[1], 0.05, "Regularized (large lambda):\nsmoother boundary, generalizes"),
]:
    model = make_pipeline(PolynomialFeatures(degree=5, include_bias=False),
                          LogisticRegression(C=C, max_iter=5000))
    model.fit(X, y)
    zz = model.predict_proba(grid)[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[0, 0.5, 1],
                colors=["#dbeafe", "#fee2e2"], alpha=0.9)
    ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.6)
    ax.scatter(neg[:, 0], neg[:, 1], marker="o", facecolors="none",
               edgecolors="tab:blue", s=32, label="y = 0")
    ax.scatter(pos[:, 0], pos[:, 1], marker="x", color="tab:red", s=32,
               label="y = 1")
    ax.set_xlabel("x1")
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel("x2")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-regularized-boundary.png")
plt.close(fig)

print("charts done:", sorted(os.listdir("Charts")))
