# Generates the charts shown in the Week 01 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)
os.makedirs("Charts", exist_ok=True)

# Synthetic Portland-style housing data used in several charts:
# size in square feet, price in thousands of dollars.
sizes = rng.uniform(600, 3500, 47)
prices = 0.15 * sizes + 50 + rng.normal(0, 45, 47)
w_fit, b_fit = np.polyfit(sizes, prices, 1)


def cost(w, b):
    return np.mean((w * sizes + b - prices) ** 2) / 2


# ---------- 1. Video 5: classification, benign vs malignant ----------
n = 40
benign_size = rng.normal(2.2, 0.8, n)
benign_age = rng.normal(42, 9, n)
malig_size = rng.normal(4.6, 0.9, n)
malig_age = rng.normal(58, 9, n)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(benign_size, benign_age, marker="o", facecolors="none",
           edgecolors="tab:blue", s=55, label="benign (y = 0)")
ax.scatter(malig_size, malig_age, marker="x", color="tab:red", s=55,
           label="malignant (y = 1)")
xs = np.array([0.5, 6.5])
ax.plot(xs, 18 + 8 * xs, color="black", lw=1.5, label="boundary line")
ax.scatter([3.0], [38], marker="o", s=110, color="tab:green",
           label="new patient")
ax.set_xlabel("tumor size")
ax.set_ylabel("age (years)")
ax.set_title("Classification: two categories, boundary separates them")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-classification.png")
plt.close(fig)

# ---------- 2. Video 6: clustering, unlabeled groups ----------
c1 = rng.normal([2, 2], 0.55, (45, 2))
c2 = rng.normal([5.5, 5], 0.55, (45, 2))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(c1[:, 0], c1[:, 1], s=22, color="tab:blue")
ax.scatter(c2[:, 0], c2[:, 1], s=22, color="tab:red")
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("Clustering: no labels, algorithm finds the two groups")
fig.tight_layout()
fig.savefig("Charts/chart-clustering.png")
plt.close(fig)

# ---------- 3. Video 9: house prices, straight line fit ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(sizes, prices, marker="x", color="tab:red", s=45,
           label="training examples (47 houses)")
xs = np.array([500, 3600])
ax.plot(xs, w_fit * xs + b_fit, color="tab:blue",
        label=f"f(x) = {w_fit:.3f}x + {b_fit:.0f}")
pred_1250 = w_fit * 1250 + b_fit
ax.plot([1250, 1250], [0, pred_1250], "--", color="gray", lw=1)
ax.plot([500, 1250], [pred_1250, pred_1250], "--", color="gray", lw=1)
ax.scatter([1250], [pred_1250], color="black", zorder=5)
ax.annotate(f"1250 sq ft -> about ${pred_1250:.0f}k", (1250, pred_1250),
            textcoords="offset points", xytext=(10, -18), fontsize=9)
ax.set_xlabel("size (square feet)")
ax.set_ylabel("price (thousands of $)")
ax.set_title("Linear regression on house prices (Portland-style data)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-house-fit.png")
plt.close(fig)

# ---------- 4. Video 12: cost J(w) parabola, simplified model f(x) = wx ----------
# Training set (1,1), (2,2), (3,3) from the video.
ws = np.linspace(-1, 2.2, 200)
Js = (ws - 1) ** 2 * (1 + 4 + 9) / 6
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(ws, Js, color="tab:blue")
for w0 in [-0.5, 0, 0.5, 1]:
    j0 = (w0 - 1) ** 2 * 14 / 6
    ax.scatter([w0], [j0], color="tab:red", zorder=5)
    ax.annotate(f"w={w0}, J={j0:.2f}", (w0, j0), textcoords="offset points",
                xytext=(6, 6), fontsize=9)
ax.set_xlabel("w")
ax.set_ylabel("J(w)")
ax.set_title("Cost function J(w) for f(x) = wx on (1,1), (2,2), (3,3)")
fig.tight_layout()
fig.savefig("Charts/chart-cost-parabola.png")
plt.close(fig)

# ---------- 5/6. Videos 13-14: 3D bowl + contour of J(w, b) ----------
W, B = np.meshgrid(np.linspace(-0.3, 0.55, 120), np.linspace(-250, 950, 120))
J = np.zeros_like(W)
for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        J[i, j] = cost(W[i, j], B[i, j])

fig = plt.figure(figsize=(7.5, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(W, B, J, cmap="viridis", linewidth=0, antialiased=True)
ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("J(w, b)")
ax.set_title("J(w, b): a bowl with one minimum")
fig.tight_layout()
fig.savefig("Charts/chart-cost-surface.png")
plt.close(fig)

levels = np.geomspace(3000, 400000, 14)
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.contour(W, B, J, levels=levels, colors="tab:blue", linewidths=0.8)
ax.scatter([w_fit], [b_fit], marker="x", color="tab:red", s=90,
           label=f"minimum (w={w_fit:.2f}, b={b_fit:.0f})")
ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_title("Contour plot of J(w, b): ellipses of equal cost")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-cost-contour.png")
plt.close(fig)

# Video 14: example (w, b) choices on the same contour plot.
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.contour(W, B, J, levels=levels, colors="tab:blue", linewidths=0.8)
examples = [(-0.15, 800, "w=-0.15, b=800: bad fit, high cost"),
            (0.0, 360, "w=0, b=360: flat line"),
            (0.02, 120, "still not great"),
            (w_fit + 0.02, b_fit + 25, "good fit, near the minimum")]
for w0, b0, label in examples:
    ax.scatter([w0], [b0], s=55, zorder=5)
    ax.annotate(label, (w0, b0), textcoords="offset points",
                xytext=(8, 4), fontsize=8)
ax.scatter([w_fit], [b_fit], marker="x", color="tab:red", s=90,
           label="minimum")
ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_title("Different (w, b) choices: closer to center = lower cost")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-contour-examples.png")
plt.close(fig)

# ---------- 7. Video 17: tangent line = derivative, step downhill ----------
ws = np.linspace(-1, 3, 200)
Js = (ws - 1) ** 2 + 0.3
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, w0 in zip(axes, [2.3, -0.3]):
    ax.plot(ws, Js, color="tab:blue")
    slope = 2 * (w0 - 1)
    tx = np.array([w0 - 0.7, w0 + 0.7])
    ax.plot(tx, (w0 - 1) ** 2 + 0.3 + slope * (tx - w0), "--",
            color="tab:red", label=f"tangent, slope = {slope:.1f}")
    ax.scatter([w0], [(w0 - 1) ** 2 + 0.3], color="black", zorder=5)
    step = -0.25 * slope
    ax.annotate("", xy=(w0 + step, (w0 - 1) ** 2 + 0.3),
                xytext=(w0, (w0 - 1) ** 2 + 0.3),
                arrowprops=dict(arrowstyle="->", color="tab:green", lw=2))
    ax.set_xlabel("w")
    ax.legend(fontsize=8)
axes[0].set_ylabel("J(w)")
axes[0].set_title("positive slope: w decreases (move left)")
axes[1].set_title("negative slope: w increases (move right)")
fig.tight_layout()
fig.savefig("Charts/chart-tangent-derivative.png")
plt.close(fig)

# ---------- 8. Video 18: learning rate too small / good / too large ----------
def gd_path(alpha, steps, w0=2.6):
    path = [w0]
    w = w0
    for _ in range(steps):
        w = w - alpha * 2 * (w - 1)
        path.append(w)
        if abs(w) > 6:
            break
    return np.array(path)

ws = np.linspace(-2.5, 4.5, 200)
Js = (ws - 1) ** 2 + 0.3
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, alpha, steps, title in [
        (axes[0], 0.02, 12, "alpha too small: slow baby steps"),
        (axes[1], 0.3, 8, "alpha just right: reaches minimum"),
        (axes[2], 1.15, 6, "alpha too large: overshoots, diverges")]:
    ax.plot(ws, Js, color="tab:blue")
    path = gd_path(alpha, steps)
    ax.plot(path, (path - 1) ** 2 + 0.3, "o-", color="tab:red", ms=4, lw=1)
    ax.set_xlabel("w")
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 12)
axes[0].set_ylabel("J(w)")
fig.tight_layout()
fig.savefig("Charts/chart-learning-rate.png")
plt.close(fig)

# ---------- 9. Video 20: gradient descent trajectory + cost decreasing ----------
# Scale size to thousands of sq ft so plain gradient descent behaves.
x = sizes / 1000.0
y = prices
w, b, alpha = -0.1, 900.0, 0.01
path_w, path_b, costs = [w], [b], [np.mean((w * x + b - y) ** 2) / 2]
for _ in range(4000):
    err = w * x + b - y
    dw = np.mean(err * x)
    db = np.mean(err)
    w, b = w - alpha * dw, b - alpha * db
    path_w.append(w / 1000.0)  # back to per-sq-ft slope for the contour axes
    path_b.append(b)
    costs.append(np.mean((w * x + b - y) ** 2) / 2)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].contour(W, B, J, levels=levels, colors="tab:blue", linewidths=0.7)
axes[0].plot(path_w[::60], path_b[::60], "o-", color="tab:red", ms=3, lw=1)
axes[0].scatter([w_fit], [b_fit], marker="x", color="black", s=90,
                label="global minimum")
axes[0].set_xlabel("w")
axes[0].set_ylabel("b")
axes[0].set_title("Trajectory of (w, b) on the contour plot")
axes[0].legend(fontsize=8)
axes[1].plot(costs, color="tab:blue")
axes[1].set_xlabel("iteration")
axes[1].set_ylabel("J(w, b)")
axes[1].set_title("Cost decreases every iteration")
fig.tight_layout()
fig.savefig("Charts/chart-gd-trajectory.png")
plt.close(fig)

print("charts written:", sorted(os.listdir("Charts")))
print(f"housing fit: w = {w_fit:.4f}, b = {b_fit:.1f}, "
      f"prediction at 1250 sq ft = {pred_1250:.0f}k")
