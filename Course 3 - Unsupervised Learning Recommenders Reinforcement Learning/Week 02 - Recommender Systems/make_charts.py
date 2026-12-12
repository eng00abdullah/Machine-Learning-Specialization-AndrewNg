# Generates the charts/diagrams shown in the Week 02 videos
# (Course 3: Unsupervised Learning, Recommenders, Reinforcement Learning
#  — Recommender Systems + optional PCA).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["figure.dpi"] = 150
os.makedirs("Charts", exist_ok=True)

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
RED = "#c53030"
GREY = "#4a5568"
PURPLE = "#6b46c1"
PINK = "#b83280"

rng = np.random.default_rng(3)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"Charts/{name}")
    plt.close(fig)
    print("saved", name)


# The running example from the videos: 5 movies x 4 users, ? = not rated.
movies = ["Love at\nLast", "Romance\nForever", "Cute Puppies\nof Love",
          "Nonstop Car\nChases", "Swords vs\nKarate"]
users = ["Alice", "Bob", "Carol", "Dave"]
Y = np.array([[5, 5, np.nan, 0, 0],
              [5, np.nan, 4, 0, 0],
              [0, np.nan, 0, 5, 5],
              [0, 0, np.nan, 4, 0]], dtype=float)  # users x movies

# ---------- Video 1: the ratings matrix ----------
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.imshow(np.where(np.isnan(Y), -1, Y), cmap="YlGnBu", vmin=-1, vmax=5)
for i in range(4):
    for j in range(5):
        txt = "?" if np.isnan(Y[i, j]) else f"{Y[i, j]:.0f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=13,
                color=RED if txt == "?" else "black", fontweight="bold")
ax.set_xticks(range(5), movies, fontsize=8)
ax.set_yticks(range(4), users)
ax.set_title("Movie ratings y(i,j): predict the ? entries, recommend the high ones")
save(fig, "chart-ratings-matrix.png")

# ---------- Video 2: per-item features (romance vs action) ----------
feat = np.array([[0.9, 0.0], [1.0, 0.01], [0.99, 0.0],
                 [0.1, 1.0], [0.0, 0.9]])  # x1 romance, x2 action
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.scatter(feat[:, 0], feat[:, 1], s=90, color=PINK, zorder=3)
for (x1, x2), name in zip(feat, ["Love at Last", "Romance Forever",
                                 "Cute Puppies of Love", "Nonstop Car Chases",
                                 "Swords vs Karate"]):
    ax.annotate(name, (x1, x2), textcoords="offset points",
                xytext=(6, 6), fontsize=8)
# Alice w = [5, 0]: predicted rating grows with x1 only
xs = np.linspace(0, 1.05, 50)
for level in [1, 2, 3, 4, 5]:
    ax.axvline(level / 5, color=GREY, lw=0.7, ls="--")
    ax.text(level / 5, 1.04, f"pred {level}", fontsize=7, ha="center",
            color=GREY)
ax.set_xlabel("$x_1$ romance"), ax.set_ylabel("$x_2$ action")
ax.set_xlim(-0.05, 1.15), ax.set_ylim(-0.08, 1.15)
ax.set_title("Alice: $w^{(1)} = [5, 0]$, $b^{(1)} = 0$ — rating $\\approx 5x_1$")
save(fig, "chart-per-item-features.png")

# ---------- Video 3: collaborative filtering learns the features ----------
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.scatter(feat[:, 0], feat[:, 1], s=90, color=PINK, label="movie $x^{(i)}$")
for (x1, x2), name in zip(feat, ["Love at Last", "Romance Forever",
                                 "Cute Puppies", "Nonstop Car Chases",
                                 "Swords vs Karate"]):
    ax.annotate(name, (x1, x2), textcoords="offset points",
                xytext=(6, 6), fontsize=8)
# user preference vectors w: Alice/Bob love romance, Carol/Dave action
for w, name, col in [((1.0, 0.05), "Alice, Bob $w\\approx[5,0]$", BLUE),
                     ((0.05, 1.0), "Carol, Dave $w\\approx[0,5]$", ORANGE)]:
    ax.annotate("", xy=w, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(w[0] + 0.03, w[1] + 0.03, name, fontsize=9, color=col)
ax.set_xlabel("learned feature 1"), ax.set_ylabel("learned feature 2")
ax.set_xlim(-0.08, 1.35), ax.set_ylim(-0.08, 1.2)
ax.set_title("Nobody labels the axes: $x^{(i)}$ and $w^{(j)}$ are both learned")
ax.legend(fontsize=8, loc="center right")
save(fig, "chart-collaborative-filtering.png")

# ---------- Video 5: mean normalization ----------
mu = np.nanmean(Y, axis=0)  # per movie: 2.5, 2.5, 2, 2.25, 1.25
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
for ax, data, title in [(axes[0], Y, "Original ratings"),
                        (axes[1], Y - mu[None, :],
                         "After subtracting $\\mu_i$ per movie")]:
    ax.imshow(np.where(np.isnan(data), np.nan, data), cmap="RdYlGn",
              vmin=-2.5, vmax=5 if ax is axes[0] else 2.5)
    for i in range(4):
        for j in range(5):
            txt = "?" if np.isnan(data[i, j]) else f"{data[i, j]:.2f}".rstrip("0").rstrip(".")
            ax.text(j, i, txt, ha="center", va="center", fontsize=9)
    ax.set_xticks(range(5), [m.replace("\n", " ") for m in movies],
                  fontsize=6.5, rotation=20, ha="left")
    ax.set_title(title, fontsize=10)
axes[0].set_yticks(range(4), users)
fig.suptitle("Movie means $\\mu$ = [2.5, 2.5, 2, 2.25, 1.25]; "
             "new user Eve gets $\\mu_i$, not 0", fontsize=10)
save(fig, "chart-mean-normalization.png")

# ---------- Video 6: TensorFlow training, cost over epochs ----------
epochs = np.arange(201)
cost_curve = 55 + 245 * np.exp(-epochs / 45) + rng.normal(0, 1.2, 201)
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.plot(epochs, cost_curve, color=BLUE)
ax.set_xlabel("epoch"), ax.set_ylabel("cost $J(X, W, b)$")
ax.set_title("Adam minimizes $J$ over X, W, b together (illustrative curve)")
save(fig, "chart-tf-collaborative.png")

# ---------- Video 7: finding related items ----------
items = rng.normal(0, 1, (40, 2))
items[:12] += [2.2, 1.6]     # a cluster of similar items
items[12:24] += [-2.0, 1.8]
items[24:] += [0.2, -2.2]
q = items[0]
d = np.linalg.norm(items - q, axis=1)
nearest = np.argsort(d)[1:6]
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.scatter(items[:, 0], items[:, 1], s=45, color=GREY, label="items $x^{(k)}$")
ax.scatter(items[nearest, 0], items[nearest, 1], s=110, facecolors="none",
           edgecolors=GREEN, lw=2, label="5 closest = related items")
ax.scatter([q[0]], [q[1]], s=160, marker="*", color=RED,
           label="item $i$ you liked")
ax.set_xlabel("feature 1"), ax.set_ylabel("feature 2")
ax.set_title("Related items: smallest $\\|x^{(k)} - x^{(i)}\\|^2$")
ax.legend(fontsize=8)
save(fig, "chart-related-items.png")

# ---------- Video 8: collaborative vs content-based ----------
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
for ax, title, lines, col in [
        (axes[0], "Collaborative filtering",
         ["learn $x^{(i)}$ per item", "from other users' ratings",
          "cold start: new item", "has no ratings yet"], BLUE),
        (axes[1], "Content-based filtering",
         ["use item/user features", "genre, cast, age, ...",
          "new item OK if its", "features are known"], PURPLE)]:
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 0.08), 0.9, 0.84,
                                boxstyle="round,pad=0.03",
                                fc="white", ec=col, lw=2))
    ax.text(0.5, 0.82, title, ha="center", fontsize=11,
            fontweight="bold", color=col)
    for k, line in enumerate(lines):
        ax.text(0.5, 0.62 - 0.14 * k, line, ha="center", fontsize=9.5)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
save(fig, "chart-collab-vs-content.png")

# ---------- Video 9: content-based two towers ----------
fig, ax = plt.subplots(figsize=(8.0, 4.2))
ax.axis("off"), ax.set_xlim(0, 10), ax.set_ylim(0, 5)
boxes = [(0.3, 3.1, "user features\nage, gender,\nrated genres", BLUE),
         (0.3, 0.5, "item features\ngenre, cast,\nrelease year", PURPLE),
         (3.6, 3.1, "user network\n$v_u$", BLUE),
         (3.6, 0.5, "item network\n$v_m$", PURPLE),
         (7.0, 1.8, "dot product\n$v_u \\cdot v_m$\n= predicted rating", GREEN)]
for x, y, txt, col in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 2.5, 1.4,
                                boxstyle="round,pad=0.05",
                                fc="white", ec=col, lw=2))
    ax.text(x + 1.25, y + 0.7, txt, ha="center", va="center", fontsize=9)
for (x1, y1), (x2, y2) in [((2.8, 3.8), (3.6, 3.8)), ((2.8, 1.2), (3.6, 1.2)),
                           ((6.1, 3.8), (7.6, 3.2)), ((6.1, 1.2), (7.6, 1.8))]:
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=14, color=GREY))
ax.set_title("Content-based filtering: two towers, one dot product")
save(fig, "chart-content-towers.png")

# ---------- Video 10: retrieval then ranking ----------
fig, ax = plt.subplots(figsize=(6.8, 4.4))
stages = ["catalogue\n10 million items", "retrieval\n~1000 candidates",
          "ranking\nscore each one", "show top 10"]
widths = [10, 5.5, 3.2, 1.6]
cols = [GREY, BLUE, PURPLE, GREEN]
for k, (s, w, c) in enumerate(zip(stages, widths, cols)):
    y = 3 - k
    ax.barh(y, w, height=0.62, color=c, alpha=0.85)
    ax.text(w + 0.25, y, s, va="center", fontsize=9.5)
ax.set_xlim(0, 13.5), ax.set_ylim(-0.6, 3.7)
ax.axis("off")
ax.set_title("Large catalogue: retrieve candidates first, then rank")
save(fig, "chart-retrieval-ranking.png")

# ---------- Video 13: PCA projection onto a line ----------
t = rng.normal(0, 2.2, 160)
Xp = np.column_stack([t, 0.6 * t]) + rng.normal(0, 0.45, (160, 2))
mu_p = Xp.mean(axis=0)
U, S, Vt = np.linalg.svd(np.cov((Xp - mu_p).T))
axis = U[:, 0]
proj = mu_p + np.outer((Xp - mu_p) @ axis, axis)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), sharex=True, sharey=True)
axes[0].scatter(Xp[:, 0], Xp[:, 1], s=18, color=GREY)
line = mu_p + np.outer(np.linspace(-6, 6, 10), axis)
axes[0].plot(line[:, 0], line[:, 1], color=RED, lw=2,
             label="line that fits the data")
axes[0].set_title("2-D data, mostly along one direction")
axes[0].legend(fontsize=8)
for p, q_ in list(zip(Xp, proj))[::14]:
    axes[1].plot([p[0], q_[0]], [p[1], q_[1]], color=GREY, lw=0.7)
axes[1].scatter(Xp[:, 0], Xp[:, 1], s=18, color=GREY, alpha=0.5)
axes[1].scatter(proj[:, 0], proj[:, 1], s=22, color=RED,
                label="projected: one number $z$ each")
axes[1].plot(line[:, 0], line[:, 1], color=RED, lw=1.2)
axes[1].set_title("Project: 2 features $\\rightarrow$ 1 feature")
axes[1].legend(fontsize=8)
save(fig, "chart-pca-projection.png")

# ---------- Video 14: choosing K, variance explained ----------
# Same generated data as week02_code.py section 2 (seed continues).
Z = rng.normal(0, 1, (500, 3))
A = rng.normal(0, 1, (3, 10))
Xd = Z @ A + 0.3 * rng.normal(0, 1, (500, 10))
Xd -= Xd.mean(axis=0)
svals = np.linalg.svd((Xd.T @ Xd) / 500, compute_uv=False)
cum = np.cumsum(svals) / svals.sum()
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(range(1, 11), 100 * cum, "o-", color=BLUE)
ax.axhline(99, color=RED, ls="--", label="99% variance retained")
ax.set_xlabel("K (number of principal components kept)")
ax.set_ylabel("variance retained (%)")
ax.set_xticks(range(1, 11))
ax.set_title("Pick the smallest K keeping e.g. 99% of the variance")
ax.legend(fontsize=8)
save(fig, "chart-pca-variance.png")

# ---------- Video 15: PCA in code, singular values ----------
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.bar(range(1, 11), 100 * svals / svals.sum(), color=PURPLE)
ax.set_xlabel("principal component"), ax.set_ylabel("variance explained (%)")
ax.set_xticks(range(1, 11))
ax.set_title("SVD output: first components carry almost all the variance")
save(fig, "chart-pca-code.png")

print("done:", len(os.listdir("Charts")), "charts")
