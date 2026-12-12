# Generates the charts/diagrams shown in the Week 04 videos
# (Course 2: Advanced Learning Algorithms — Decision Trees).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

plt.rcParams["figure.dpi"] = 150
os.makedirs("Charts", exist_ok=True)

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
GREY = "#4a5568"
LIGHT = "#ebf4fa"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"Charts/{name}")
    plt.close(fig)
    print("saved", name)


def node(ax, x, y, text, leaf=False, w=2.6, h=0.85, fs=10):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.18" if not leaf else "square,pad=0.06",
        facecolor="#e6f4ea" if leaf else LIGHT,
        edgecolor=GREEN if leaf else BLUE, linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def edge(ax, x1, y1, x2, y2, label=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.3))
    if label:
        ax.text((x1 + x2) / 2 + 0.12, (y1 + y2) / 2, label,
                fontsize=9, color=GREY, ha="left", va="center")


def entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


# ---------- 1. Cat classification decision tree (video 1) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.4)
ax.axis("off")
node(ax, 5, 4.7, "Ear shape\n(root node)")
node(ax, 2.6, 3.1, "Face shape")
node(ax, 7.4, 3.1, "Whiskers")
node(ax, 1.4, 1.2, "Cat", leaf=True, w=1.7)
node(ax, 3.8, 1.2, "Not cat", leaf=True, w=1.7)
node(ax, 6.2, 1.2, "Cat", leaf=True, w=1.7)
node(ax, 8.6, 1.2, "Not cat", leaf=True, w=1.7)
edge(ax, 4.3, 4.35, 3.0, 3.55, "pointy")
edge(ax, 5.7, 4.35, 7.0, 3.55, "floppy")
edge(ax, 2.1, 2.7, 1.6, 1.65, "round")
edge(ax, 3.1, 2.7, 3.6, 1.65, "not round")
edge(ax, 6.9, 2.7, 6.4, 1.65, "present")
edge(ax, 7.9, 2.7, 8.4, 1.65, "absent")
ax.text(5, 0.25, "Ovals = decision nodes, boxes at the bottom = leaf nodes (predictions)",
        ha="center", fontsize=9.5, color=GREY)
ax.set_title("A decision tree for cat vs not cat", fontsize=12)
save(fig, "chart-cat-tree.png")

# ---------- 2. Entropy curve (video 3) ----------
fig, ax = plt.subplots(figsize=(7, 4.2))
p = np.linspace(0, 1, 400)
ax.plot(p, entropy(p), color=BLUE, lw=2.2)
points = [(0.0, "all dogs\nH = 0", 0.02), (1 / 3, "2 cats, 4 dogs\nH = 0.92", 0.26),
          (0.5, "3 cats, 3 dogs\nH = 1 (most impure)", 0.58),
          (5 / 6, "5 cats, 1 dog\nH = 0.65", 5 / 6), (1.0, "all cats\nH = 0", 0.98)]
for x, lab, tx in points:
    ax.plot([x], [entropy(np.array([x]))[0]], "o", color=ORANGE, ms=7, zorder=5)
    y = entropy(np.array([x]))[0] + 0.045
    if x == 0.5:
        y = 1.04
    ax.annotate(lab, (x, entropy(np.array([x]))[0]), xytext=(tx, y),
                ha="center", va="bottom", fontsize=9)
ax.set_xlabel("p1 = fraction of examples that are cats")
ax.set_ylabel("Entropy H(p1)")
ax.set_ylim(-0.05, 1.28)
ax.set_title("Entropy measures impurity: 0 = pure, 1 = 50/50 mix")
ax.grid(alpha=0.3)
save(fig, "chart-entropy.png")

# ---------- 3. Information gain comparison (video 4) ----------
fig, ax = plt.subplots(figsize=(7, 4.2))
features = ["Ear shape", "Whiskers", "Face shape"]
ig = [0.28, 0.12, 0.03]
bars = ax.bar(features, ig, color=[GREEN, BLUE, GREY], width=0.55)
for b, v in zip(bars, ig):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
            ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Information gain (reduction in entropy)")
ax.set_ylim(0, 0.34)
ax.set_title("Root node split: ear shape gives the highest information gain")
ax.grid(axis="y", alpha=0.3)
save(fig, "chart-info-gain.png")

# ---------- 4. One-hot encoding (video 6) ----------
fig, ax = plt.subplots(figsize=(8.5, 3.9))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.6)
ax.axis("off")
rows = [
    ("Example", "Ear shape", "Pointy?", "Floppy?", "Oval?"),
    ("1", "pointy", "1", "0", "0"),
    ("2", "oval", "0", "0", "1"),
    ("3", "floppy", "0", "1", "0"),
    ("4", "pointy", "1", "0", "0"),
]
col_x = [1.1, 3.3, 5.5, 7.2, 8.9]
for r, row in enumerate(rows):
    y = 3.9 - r * 0.72
    for c, val in enumerate(row):
        header = r == 0
        hot = (not header and c >= 2 and val == "1")
        rect = plt.Rectangle((col_x[c] - 0.78, y - 0.32), 1.56, 0.64,
                             facecolor="#c6f6d5" if hot else ("#e2e8f0" if header else "white"),
                             edgecolor=GREY, lw=0.9)
        ax.add_patch(rect)
        ax.text(col_x[c], y, val, ha="center", va="center",
                fontsize=10.5, fontweight="bold" if header or hot else "normal")
ax.annotate("", xy=(4.55, 3.9), xytext=(4.25, 3.9),
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
ax.text(5, 0.25, "k = 3 values become k = 3 binary features; exactly one is 1 (the \"hot\" one)",
        ha="center", fontsize=9.5, color=GREY)
ax.set_title("One-hot encoding of a categorical feature", fontsize=12)
save(fig, "chart-one-hot.png")

# ---------- 5. Continuous feature threshold (video 7) ----------
# Weights consistent with the video: <=8 -> 2 cats; <=9 -> 4 cats; root 5 cats / 5 dogs.
cat_w = [6.5, 7.5, 8.6, 8.9, 11.0]
dog_w = [9.5, 10.5, 12.0, 14.0, 17.0]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
rng = np.random.default_rng(3)
ax.scatter(cat_w, 1 + rng.normal(0, 0.03, len(cat_w)), s=90, color=GREEN,
           label="cat (y = 1)", zorder=5)
ax.scatter(dog_w, 0 + rng.normal(0, 0.03, len(dog_w)), s=90, color=ORANGE,
           marker="s", label="not cat (y = 0)", zorder=5)
for thr, igv, col in [(8, 0.24, GREY), (9, 0.61, GREEN), (13, 0.40, GREY)]:
    ax.axvline(thr, color=col, ls="--" if col == GREY else "-", lw=1.6 if col == GREEN else 1.2)
    ax.text(thr + 0.12, 1.28, f"weight <= {thr}\nIG = {igv:.2f}", fontsize=9, color=col)
ax.set_xlabel("Weight (lbs)")
ax.set_ylabel("Label")
ax.set_yticks([0, 1])
ax.set_ylim(-0.35, 1.55)
ax.set_title("Trying thresholds for a continuous feature")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.3)
save(fig, "chart-weight-threshold.png")

# ---------- 6. Regression tree (video 8) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.4)
ax.axis("off")
node(ax, 5, 4.7, "Ear shape")
node(ax, 2.6, 3.1, "Face shape")
node(ax, 7.4, 3.1, "Face shape")
node(ax, 1.4, 1.2, "predict\n8.35 lbs", leaf=True, w=1.9)
node(ax, 3.8, 1.2, "predict\n9.2 lbs", leaf=True, w=1.9)
node(ax, 6.2, 1.2, "predict\n17.70 lbs", leaf=True, w=1.9)
node(ax, 8.6, 1.2, "predict\n9.90 lbs", leaf=True, w=1.9)
edge(ax, 4.3, 4.35, 3.0, 3.55, "pointy")
edge(ax, 5.7, 4.35, 7.0, 3.55, "floppy")
edge(ax, 2.1, 2.7, 1.6, 1.7, "round")
edge(ax, 3.1, 2.7, 3.6, 1.7, "not round")
edge(ax, 6.9, 2.7, 6.4, 1.7, "round")
edge(ax, 7.9, 2.7, 8.4, 1.7, "not round")
ax.text(5, 0.25, "Each leaf predicts the average weight of its training examples",
        ha="center", fontsize=9.5, color=GREY)
ax.set_title("A regression tree predicting weight", fontsize=12)
save(fig, "chart-regression-tree.png")

# ---------- 7. Ensemble voting (video 9) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.2)
ax.axis("off")
node(ax, 5, 4.6, "New example:\npointy, not round, whiskers", w=3.6, h=0.95, fs=10)
for i, (x, pred) in enumerate([(2, "Tree 1\nCat"), (5, "Tree 2\nNot cat"), (8, "Tree 3\nCat")]):
    node(ax, x, 2.7, pred, leaf=(pred.endswith("Cat") and "Not" not in pred), w=2.0, h=0.95)
    edge(ax, 5, 4.1, x, 3.25)
node(ax, 5, 0.9, "Majority vote: Cat (2 of 3)", w=3.4, h=0.85)
for x in (2, 5, 8):
    edge(ax, x, 2.2, 5, 1.35)
ax.set_title("A tree ensemble: many trees vote on the prediction", fontsize=12)
save(fig, "chart-ensemble-vote.png")

# ---------- 8. Sampling with replacement (video 10) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.6)
ax.axis("off")
colors = ["#e53e3e", "#ecc94b", "#38a169", "#3182ce"]
names = ["red", "yellow", "green", "blue"]
ax.text(2.2, 4.15, "Bag: 4 tokens", ha="center", fontsize=11, fontweight="bold")
for i, (c, n) in enumerate(zip(colors, names)):
    ax.add_patch(Circle((1.1 + i * 0.75, 3.3), 0.32, facecolor=c, edgecolor=GREY))
    ax.text(1.1 + i * 0.75, 2.75, n, ha="center", fontsize=9)
ax.annotate("", xy=(5.1, 3.3), xytext=(4.35, 3.3),
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.2))
ax.text(4.72, 3.62, "pick, put back,\nshake, repeat", ha="center", fontsize=9, color=GREY)
ax.text(7.6, 4.15, "Sampled 4 times:", ha="center", fontsize=11, fontweight="bold")
seq = [2, 1, 3, 3]  # green, yellow, blue, blue
for i, idx in enumerate(seq):
    ax.add_patch(Circle((6.3 + i * 0.85, 3.3), 0.32, facecolor=colors[idx], edgecolor=GREY))
    ax.text(6.3 + i * 0.85, 2.75, names[idx], ha="center", fontsize=9)
ax.text(5, 1.55, "Result: green, yellow, blue, blue — blue twice, red never.\n"
                 "With replacement, the new set is similar to the original but not identical.",
        ha="center", fontsize=10.5, color=GREY)
ax.set_title("Sampling with replacement", fontsize=12)
save(fig, "chart-sampling.png")

# ---------- 9. Random forest / bagging (video 11) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.6)
ax.axis("off")
node(ax, 5, 5.0, "Original training set (m examples)", w=4.2, h=0.8)
for i, x in enumerate([1.7, 5, 8.3]):
    edge(ax, 5, 4.55, x, 3.95)
    node(ax, x, 3.55, f"Sample with\nreplacement #{i + 1}", w=2.5, h=0.85, fs=9.5)
    edge(ax, x, 3.1, x, 2.55)
    node(ax, x, 2.1, f"Tree {i + 1}", leaf=True, w=1.8, h=0.75)
    edge(ax, x, 1.7, 5, 1.05)
ax.text(8.3, 3.55, "", ha="center")
node(ax, 5, 0.65, "Vote (B trees, e.g. B = 100)", w=3.6, h=0.8)
ax.text(9.55, 2.1, "...", fontsize=16, ha="center")
ax.set_title("Bagging: many resampled training sets, many trees, one vote", fontsize=12)
save(fig, "chart-random-forest.png")

# ---------- 10. Boosting idea (video 12) ----------
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.2)
ax.axis("off")
steps = [
    (1.8, "Tree 1\ntrained on\nall examples"),
    (5.0, "Tree 2\nfocuses on the\nexamples Tree 1\ngot wrong"),
    (8.2, "Tree 3\nfocuses on what\nTrees 1-2 still\nget wrong"),
]
for x, text in steps:
    node(ax, x, 3.4, text, w=2.6, h=1.5, fs=10)
edge(ax, 3.15, 3.4, 3.65, 3.4)
edge(ax, 6.35, 3.4, 6.85, 3.4)
ax.text(3.4, 4.45, "misclassified\nexamples get\nhigher weight", ha="center", fontsize=9, color=ORANGE)
ax.text(6.6, 4.45, "repeat B times", ha="center", fontsize=9, color=ORANGE)
node(ax, 5, 1.15, "Ensemble prediction (XGBoost)", w=4.0, h=0.85)
for x, _ in steps:
    edge(ax, x, 2.6, 5, 1.6)
ax.text(5, 0.3, "Like deliberate practice: spend effort on the parts you still get wrong",
        ha="center", fontsize=9.5, color=GREY)
ax.set_title("Boosting: each new tree focuses on past mistakes", fontsize=12)
save(fig, "chart-boosting.png")

print("done")
