# Generates the charts/diagrams shown in the Week 01 videos
# (Course 3: Unsupervised Learning, Recommenders, Reinforcement Learning
#  — Unsupervised Learning: clustering + anomaly detection).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

plt.rcParams["figure.dpi"] = 150
os.makedirs("Charts", exist_ok=True)

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
RED = "#c53030"
GREY = "#4a5568"
PURPLE = "#6b46c1"

rng = np.random.default_rng(7)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"Charts/{name}")
    plt.close(fig)
    print("saved", name)


# ---------- Video 2: what clustering finds ----------
X, y = make_blobs(n_samples=120, centers=[(2, 7), (7, 2.5)],
                  cluster_std=0.9, random_state=3)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharex=True, sharey=True)
axes[0].scatter(X[:, 0], X[:, 1], s=22, color=GREY)
axes[0].set_title("Unlabeled data: just x, no y")
for c, col in [(0, BLUE), (1, ORANGE)]:
    axes[1].scatter(X[y == c, 0], X[y == c, 1], s=22, color=col,
                    label=f"cluster {c + 1}")
axes[1].set_title("Clustering finds the groups")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
save(fig, "chart-clustering.png")

# ---------- Video 3: K-means assign/move steps ----------
X30, _ = make_blobs(n_samples=30, centers=[(2.5, 7), (7, 3)],
                    cluster_std=1.0, random_state=5)
centroids = np.array([[4.0, 8.5], [6.0, 5.5]])  # random first guess
fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharex=True, sharey=True)
titles = ["1. Random centroids", "2. Assign to nearest",
          "3. Move to the mean", "4. Repeat until converged"]
for step, ax in enumerate(axes):
    d = ((X30[:, None, :] - centroids[None]) ** 2).sum(axis=2)
    labels = d.argmin(axis=1)
    if step == 0:
        ax.scatter(X30[:, 0], X30[:, 1], s=24, color=GREY)
    else:
        for c, col in [(0, RED), (1, BLUE)]:
            ax.scatter(X30[labels == c, 0], X30[labels == c, 1],
                       s=24, color=col)
    ax.scatter(centroids[:, 0], centroids[:, 1], marker="x", s=160,
               linewidths=2.5, color="black")
    ax.set_title(titles[step], fontsize=10)
    ax.set_xlabel("$x_1$")
    if 1 <= step < 3:  # move step for next panel (panel 2 keeps initial centroids)
        for c in range(2):
            if (labels == c).any():
                centroids[c] = X30[labels == c].mean(axis=0)
    else:  # run to convergence for final panel
        for _ in range(20):
            d = ((X30[:, None, :] - centroids[None]) ** 2).sum(axis=2)
            labels = d.argmin(axis=1)
            new = np.array([X30[labels == c].mean(axis=0) for c in range(2)])
            if np.allclose(new, centroids):
                break
            centroids = new
        ax.clear()
        for c, col in [(0, RED), (1, BLUE)]:
            ax.scatter(X30[labels == c, 0], X30[labels == c, 1],
                       s=24, color=col)
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="x", s=160,
                   linewidths=2.5, color="black")
        ax.set_title(titles[step], fontsize=10)
        ax.set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
save(fig, "chart-kmeans-steps.png")

# ---------- Video 4: t-shirt sizing, no clear clusters ----------
height = rng.normal(170, 9, 300)
weight = 0.75 * (height - 170) + 68 + rng.normal(0, 7, 300)
Xt = np.column_stack([height, weight])
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xt)
order = np.argsort(km.cluster_centers_[:, 0])
names = ["S", "M", "L"]
cols = [BLUE, GREEN, ORANGE]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for rank, c in enumerate(order):
    pts = Xt[km.labels_ == c]
    ax.scatter(pts[:, 0], pts[:, 1], s=16, color=cols[rank],
               label=f"{names[rank]} cluster")
    ctr = km.cluster_centers_[c]
    ax.scatter(*ctr, marker="x", s=180, linewidths=2.5, color="black")
    ax.annotate(f"{names[rank]} centroid\n{ctr[0]:.0f} cm, {ctr[1]:.0f} kg",
                ctr, textcoords="offset points", xytext=(8, 8), fontsize=8)
ax.set_xlabel("height (cm)")
ax.set_ylabel("weight (kg)")
ax.set_title("K-means with K = 3 on continuous height/weight data")
ax.legend(fontsize=8)
save(fig, "chart-tshirt.png")

# ---------- Video 5: distortion goes down every iteration ----------
Xb, _ = make_blobs(n_samples=150, centers=[(2, 7), (7, 3), (7.5, 8)],
                   cluster_std=1.0, random_state=11)
centroids = Xb[rng.choice(len(Xb), 3, replace=False)].copy()
Js = []
for _ in range(12):
    d = ((Xb[:, None, :] - centroids[None]) ** 2).sum(axis=2)
    labels = d.argmin(axis=1)
    Js.append(d[np.arange(len(Xb)), labels].mean())
    new = np.array([Xb[labels == c].mean(axis=0) for c in range(3)])
    if np.allclose(new, centroids):
        centroids = new
        break
    centroids = new
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.plot(range(1, len(Js) + 1), Js, "o-", color=BLUE)
for i, j in enumerate(Js):
    ax.annotate(f"{j:.2f}", (i + 1, j), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=8)
ax.set_xlabel("iteration")
ax.set_ylabel("distortion $J$")
ax.set_title("Distortion never goes up: each step minimizes $J$")
ax.set_xticks(range(1, len(Js) + 1))
save(fig, "chart-distortion.png")

# ---------- Video 6: local optima ----------
Xl, _ = make_blobs(n_samples=180, centers=[(2, 3), (5.5, 8), (9, 3)],
                   cluster_std=0.85, random_state=4)
inits = [
    ("good optimum (lowest J)", np.array([[2., 3.], [5.5, 8.], [9., 3.]])),
    ("local optimum", np.array([[9.36, 4.66], [8.82, 3.94], [5.11, 7.72]])),
    ("local optimum", np.array([[1.4, 3.6], [2.6, 2.4], [7., 5.5]])),
]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True, sharey=True)
for ax, (title, init) in zip(axes, inits):
    km = KMeans(n_clusters=3, init=init, n_init=1, random_state=0).fit(Xl)
    for c, col in enumerate([BLUE, ORANGE, GREEN]):
        pts = Xl[km.labels_ == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=14, color=col)
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
               marker="x", s=150, linewidths=2.5, color="black")
    ax.set_title(f"{title}\n$J$ = {km.inertia_ / len(Xl):.2f}", fontsize=10)
    ax.set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
save(fig, "chart-local-optima.png")

# ---------- Video 7: elbow method ----------
Xe, _ = make_blobs(n_samples=300, centers=[(2, 3), (5.5, 8), (9, 3)],
                   cluster_std=0.9, random_state=6)
Ks = range(1, 9)
Js_elbow = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xe).inertia_
            / len(Xe) for k in Ks]
# smooth curve: data with no clear clusters (t-shirt-like)
Js_smooth = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xt).inertia_
             / len(Xt) for k in Ks]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].plot(list(Ks), Js_elbow, "o-", color=BLUE)
axes[0].annotate("elbow at K = 3", (3, Js_elbow[2]),
                 textcoords="offset points", xytext=(18, 14), fontsize=9,
                 arrowprops=dict(arrowstyle="->", color=GREY))
axes[0].set_title("Clear elbow: choose K = 3")
axes[1].plot(list(Ks), Js_smooth, "o-", color=ORANGE)
axes[1].set_title("No clear elbow (continuous data)")
for ax in axes:
    ax.set_xlabel("number of clusters $K$")
    ax.set_ylabel("distortion $J$")
    ax.set_xticks(list(Ks))
save(fig, "chart-elbow.png")

# ---------- Video 8: anomaly ellipses (aircraft engines) ----------
engines = rng.multivariate_normal([5, 3], [[4, 0.8], [0.8, 1]], 90)
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.scatter(engines[:, 0], engines[:, 1], s=26, marker="x", color=BLUE,
           label="normal engines")
for w, h, lab in [(3.2, 1.7, "high p(x)"), (5.6, 3.0, ""),
                  (8.2, 4.4, "low p(x)")]:
    ax.add_patch(Ellipse((5, 3), w, h, angle=18, fill=False,
                         edgecolor=GREY, linestyle="--"))
ax.annotate("high p(x)", (5, 3.9), ha="center", fontsize=9, color=GREY)
ax.annotate("low p(x)", (8.6, 4.6), ha="center", fontsize=9, color=GREY)
ax.scatter([5.4], [3.2], s=90, color=GREEN, zorder=5)
ax.annotate("$x_{test}$ here: looks OK", (5.4, 3.2),
            textcoords="offset points", xytext=(10, 10), fontsize=9)
ax.scatter([1.2], [0.4], s=90, color=RED, zorder=5)
ax.annotate("$x_{test}$ here: anomaly,\n$p(x_{test}) < \\epsilon$",
            (1.2, 0.4), textcoords="offset points", xytext=(10, -28),
            fontsize=9)
ax.set_xlabel("$x_1$ = heat")
ax.set_ylabel("$x_2$ = vibration")
ax.set_title("Density estimation: flag points where p(x) is tiny")
ax.legend(fontsize=8, loc="upper left")
save(fig, "chart-anomaly-ellipses.png")

# ---------- Video 9: Gaussian mu / sigma ----------
xs = np.linspace(-5, 8, 600)


def gauss(x, mu, sigma):
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)


fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(xs, gauss(xs, 0, 1), color=BLUE, label="$\\mu=0,\\ \\sigma=1$")
ax.plot(xs, gauss(xs, 0, 0.5), color=ORANGE,
        label="$\\mu=0,\\ \\sigma=0.5$ (thinner, taller)")
ax.plot(xs, gauss(xs, 0, 2), color=GREEN,
        label="$\\mu=0,\\ \\sigma=2$ (wider, shorter)")
ax.plot(xs, gauss(xs, 3, 0.5), color=PURPLE,
        label="$\\mu=3,\\ \\sigma=0.5$ (shifted center)")
ax.set_xlabel("$x$")
ax.set_ylabel("$p(x)$")
ax.set_title("Gaussian: $\\mu$ sets the center, $\\sigma$ sets the width"
             " (area always = 1)")
ax.legend(fontsize=8.5)
save(fig, "chart-gaussian.png")

# ---------- Video 10: p(x) contours, worked example ----------
mu = np.array([5.0, 3.0])
sigma = np.array([2.0, 1.0])
gx, gy = np.meshgrid(np.linspace(-1, 11, 300), np.linspace(-1, 7, 300))
px = gauss(gx, mu[0], sigma[0]) * gauss(gy, mu[1], sigma[1])
fig, ax = plt.subplots(figsize=(6.8, 4.4))
cf = ax.contourf(gx, gy, px, levels=14, cmap="Blues")
ax.contour(gx, gy, px, levels=[0.02], colors=RED, linewidths=1.8)
fig.colorbar(cf, ax=ax, label="$p(x) = p(x_1)\\,p(x_2)$")
ax.scatter([5], [3], s=90, color=GREEN, edgecolor="black", zorder=5)
ax.annotate("$x_{test}^{(1)}$: $p(x) \\approx 0.08 \\geq \\epsilon$\nnormal",
            (5, 3), textcoords="offset points", xytext=(12, 12), fontsize=9)
ax.scatter([8], [0.5], s=90, color=RED, edgecolor="black", zorder=5)
ax.annotate("$x_{test}^{(2)}$: $p(x) \\approx 0.0011 < \\epsilon = 0.02$\nanomaly",
            (8, 0.5), textcoords="offset points", xytext=(-150, -34),
            fontsize=9)
ax.text(9.7, 5.9, "red curve: $p(x) = \\epsilon$", color=RED, fontsize=9,
        ha="right")
ax.set_xlabel("$x_1$  ($\\mu_1=5,\\ \\sigma_1=2$)")
ax.set_ylabel("$x_2$  ($\\mu_2=3,\\ \\sigma_2=1$)")
ax.set_title("Anomaly detection: inside the epsilon contour = normal")
save(fig, "chart-anomaly-contours.png")

# ---------- Video 11: train / CV / test split ----------
fig, ax = plt.subplots(figsize=(7.5, 3.4))
sets = ["Training\n6,000 good", "Cross validation\n2,000 good + 10 anomalies",
        "Test\n2,000 good + 10 anomalies"]
good = [6000, 2000, 2000]
anom = [0, 10, 10]
xpos = np.arange(3)
ax.bar(xpos, good, color=BLUE, label="good engines (y = 0)")
ax.bar(xpos, anom, bottom=good, color=RED, label="anomalous (y = 1)")
for i, (g, a) in enumerate(zip(good, anom)):
    ax.text(i, g / 2, f"{g:,}", ha="center", va="center", color="white",
            fontsize=10)
    if a:
        ax.text(i, g + 260, f"+{a}", ha="center", fontsize=10, color=RED)
ax.set_xticks(xpos)
ax.set_xticklabels(sets, fontsize=9)
ax.set_ylabel("examples")
ax.set_title("10,000 good + 20 anomalous engines, split for evaluation")
ax.legend(fontsize=8.5)
ax.set_ylim(0, 7000)
save(fig, "chart-eval-split.png")

# ---------- Video 13: Gaussian-izing a feature ----------
skewed = rng.exponential(scale=2.0, size=4000) ** 1.6
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].hist(skewed, bins=50, color=ORANGE)
axes[0].set_title("Feature x: highly non-Gaussian")
axes[0].set_xlabel("$x$")
axes[0].set_ylabel("count")
axes[1].hist(np.log(skewed + 0.001), bins=50, color=BLUE)
axes[1].set_title("log(x + 0.001): much more Gaussian")
axes[1].set_xlabel("$\\log(x + 0.001)$")
save(fig, "chart-feature-transform.png")

print("done")
