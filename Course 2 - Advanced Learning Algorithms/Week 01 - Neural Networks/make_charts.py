# Generates the charts/diagrams shown in the Week 01 videos
# (Course 2: Advanced Learning Algorithms).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Ellipse

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)
os.makedirs("Charts", exist_ok=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------- 1. Video 2: why neural networks took off ----------
x = np.linspace(0, 10, 200)
trad = 0.55 * (1 - np.exp(-0.9 * x)) + 0.05
small = 0.62 * (1 - np.exp(-0.55 * x)) + 0.05
medium = 0.78 * (1 - np.exp(-0.42 * x)) + 0.05
large = 0.95 * (1 - np.exp(-0.30 * x)) + 0.05
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(x, trad, color="tab:gray", lw=2, label="traditional ML (logistic/linear regression)")
ax.plot(x, small, color="tab:blue", lw=2, label="small neural network")
ax.plot(x, medium, color="tab:orange", lw=2, label="medium neural network")
ax.plot(x, large, color="tab:red", lw=2, label="large neural network")
ax.set_xlabel("amount of data")
ax.set_ylabel("performance")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("More data + bigger networks = performance keeps climbing")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-performance-data.png")
plt.close(fig)


# ---------- 2. Video 3: a single neuron = logistic regression unit ----------
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
ax.axis("off")
ax.add_patch(Circle((5, 2), 1.15, facecolor="#dbeafe", edgecolor="tab:blue", lw=2))
ax.text(5, 2.25, "neuron", ha="center", va="center", fontsize=11, weight="bold")
ax.text(5, 1.7, r"$a = g(w \cdot x + b)$", ha="center", va="center", fontsize=11)
ax.annotate("", xy=(3.8, 2), xytext=(1.6, 2),
            arrowprops=dict(arrowstyle="->", lw=1.8))
ax.text(0.9, 2, "price\n$x$", ha="center", va="center", fontsize=11)
ax.annotate("", xy=(8.6, 2), xytext=(6.2, 2),
            arrowprops=dict(arrowstyle="->", lw=1.8))
ax.text(9.2, 2, "$a$\nP(top seller)", ha="center", va="center", fontsize=11)
ax.set_title("One neuron: a logistic regression unit (demand prediction)")
fig.tight_layout()
fig.savefig("Charts/chart-neuron.png")
plt.close(fig)


# ---------- 3. Video 3: demand prediction network ----------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
inputs = ["price", "shipping\ncost", "marketing", "material\nquality"]
hidden = ["affordability", "awareness", "perceived\nquality"]
in_y = [5.0, 3.7, 2.4, 1.1]
hid_y = [4.6, 3.0, 1.4]
for y, lab in zip(in_y, inputs):
    ax.add_patch(Circle((1.6, y), 0.42, facecolor="#e5e7eb", edgecolor="black"))
    ax.text(0.75, y, lab, ha="right", va="center", fontsize=9)
for y, lab in zip(hid_y, hidden):
    ax.add_patch(Circle((5.2, y), 0.5, facecolor="#dbeafe", edgecolor="tab:blue", lw=1.6))
    ax.text(5.2, y - 0.85, lab, ha="center", va="center", fontsize=9)
ax.add_patch(Circle((8.6, 3.0), 0.5, facecolor="#dcfce7", edgecolor="tab:green", lw=1.6))
ax.text(8.6, 1.9, "P(top seller)", ha="center", va="center", fontsize=9)
for y1 in in_y:
    for y2 in hid_y:
        ax.plot([2.02, 4.7], [y1, y2], color="gray", lw=0.8, alpha=0.7)
for y2 in hid_y:
    ax.plot([5.7, 8.1], [y2, 3.0], color="gray", lw=0.8, alpha=0.7)
ax.text(1.6, 5.85, "input layer\n$x$ (4 features)", ha="center", fontsize=9)
ax.text(5.2, 5.85, "hidden layer\n$a^{[1]}$ (3 activations)", ha="center", fontsize=9)
ax.text(8.6, 5.85, "output layer\n$a^{[2]}$", ha="center", fontsize=9)
ax.set_title("Demand prediction: every neuron sees every input", pad=34)
fig.tight_layout()
fig.savefig("Charts/chart-demand-network.png")
plt.close(fig)


# ---------- 4. Video 4: what hidden layers learn (faces) ----------
fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.6))
for ax in axes:
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_xticks([])
    ax.set_yticks([])
# Layer 1: short edges
for i, ang in enumerate([90, 45, 0, -45, 70, 20]):
    cx, cy = 0.6 + (i % 3) * 0.9, 2.2 - (i // 3) * 1.3
    dx, dy = 0.32 * np.cos(np.radians(ang)), 0.32 * np.sin(np.radians(ang))
    axes[0].add_patch(Rectangle((cx - 0.4, cy - 0.4), 0.8, 0.8, fill=False, edgecolor="gray"))
    axes[0].plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="black", lw=3)
axes[0].set_title("hidden layer 1\nshort edges", fontsize=10)
# Layer 2: face parts
for i in range(4):
    cx, cy = 0.75 + (i % 2) * 1.5, 2.2 - (i // 2) * 1.4
    axes[1].add_patch(Rectangle((cx - 0.6, cy - 0.55), 1.2, 1.1, fill=False, edgecolor="gray"))
    if i == 0:      # eye
        axes[1].add_patch(Ellipse((cx, cy), 0.8, 0.4, fill=False, edgecolor="black", lw=2))
        axes[1].add_patch(Circle((cx, cy), 0.12, color="black"))
    elif i == 1:    # nose corner
        axes[1].plot([cx, cx, cx + 0.35], [cy + 0.4, cy - 0.35, cy - 0.35], color="black", lw=2.5)
    elif i == 2:    # ear
        axes[1].add_patch(Ellipse((cx, cy), 0.45, 0.8, fill=False, edgecolor="black", lw=2))
    else:           # mouth
        axes[1].plot(np.linspace(cx - 0.4, cx + 0.4, 30),
                     cy - 0.25 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, 30)),
                     color="black", lw=2.5)
axes[1].set_title("hidden layer 2\nparts of faces", fontsize=10)
# Layer 3: whole face shapes
for i in range(2):
    cx, cy = 0.8 + i * 1.5, 1.5
    axes[2].add_patch(Rectangle((cx - 0.65, cy - 1.0), 1.3, 2.0, fill=False, edgecolor="gray"))
    axes[2].add_patch(Ellipse((cx, cy), 0.95, 1.6, fill=False, edgecolor="black", lw=2))
    axes[2].plot([cx - 0.2, cx + 0.2], [cy + 0.3, cy + 0.3], "ko", ms=4)
    axes[2].plot([cx - 0.2, cx + 0.2], [cy - 0.45, cy - 0.45], color="black", lw=2)
axes[2].set_title("hidden layer 3\nwhole face shapes", fontsize=10)
fig.suptitle("Nobody programs these detectors - the network learns them from data")
fig.tight_layout()
fig.savefig("Charts/chart-face-layers.png")
plt.close(fig)


# ---------- 5. Video 5: sigmoid activation ----------
z = np.linspace(-6, 6, 300)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(z, sigmoid(z), color="tab:blue", lw=2.5, label=r"$g(z) = 1/(1+e^{-z})$")
for a in [0.2, 0.3, 0.7, 0.84]:
    zz = np.log(a / (1 - a))
    ax.plot([zz], [a], "o", color="tab:red", ms=7)
    ax.annotate(f"a = {a}", (zz, a), textcoords="offset points",
                xytext=(8, 6), fontsize=10)
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.set_xlabel("z = w . x + b")
ax.set_ylabel("activation a = g(z)")
ax.set_title("The sigmoid activation function (video 5 values marked)")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("Charts/chart-sigmoid.png")
plt.close(fig)


# ---------- 6. Video 7: forward propagation architecture 64 -> 25 -> 15 -> 1 ----------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
cols = [(1.2, 8, "input\n$x = a^{[0]}$\n64 pixels\n(8x8 image)", "#e5e7eb", "black"),
        (3.9, 25, "hidden layer 1\n$a^{[1]}$\n25 units", "#dbeafe", "tab:blue"),
        (6.4, 15, "hidden layer 2\n$a^{[2]}$\n15 units", "#dbeafe", "tab:blue"),
        (8.8, 1, "output\n$a^{[3]}$\nP(digit = 1)", "#dcfce7", "tab:green")]
centers = []
for cx, n, lab, fc, ec in cols:
    ys = np.linspace(0.7, 4.6, n) if n > 1 else [2.65]
    pts = [(cx, y) for y in ys]
    centers.append(pts)
    for (px, py) in pts:
        ax.add_patch(Circle((px, py), 0.11, facecolor=fc, edgecolor=ec, lw=1.2))
    ax.text(cx, 5.35, lab, ha="center", va="center", fontsize=9)
for i in range(3):
    for (x1, y1) in centers[i][:: max(1, len(centers[i]) // 6)]:
        for (x2, y2) in centers[i + 1][:: max(1, len(centers[i + 1]) // 6)]:
            ax.plot([x1 + 0.11, x2 - 0.11], [y1, y2], color="gray", lw=0.4, alpha=0.45)
for i, lab in enumerate(["compute $a^{[1]}$", "compute $a^{[2]}$", "compute $a^{[3]}$"]):
    mid = (cols[i][0] + cols[i + 1][0]) / 2
    ax.annotate("", xy=(mid + 0.55, 0.32), xytext=(mid - 0.55, 0.32),
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(mid, 0.05, lab, fontsize=9, ha="center")
ax.set_title("Forward propagation: activations flow left to right")
fig.tight_layout()
fig.savefig("Charts/chart-forward-prop.png")
plt.close(fig)


# ---------- 7. Video 8: coffee roasting ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
tri = np.array([[175, 12], [235, 12], [205, 21]])
ax.add_patch(plt.Polygon(tri, closed=True, facecolor="#dcfce7",
                         edgecolor="tab:green", lw=1.5, label="good coffee region"))
def inside(p):
    # barycentric test against the triangle
    A = np.vstack([tri.T, np.ones(3)])
    b = np.array([p[0], p[1], 1.0])
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return False
    return np.all(w >= -1e-9)
pts = np.column_stack([rng.uniform(150, 260, 90), rng.uniform(8, 25, 90)])
good = np.array([p for p in pts if inside(p)])
bad = np.array([p for p in pts if not inside(p)])
ax.scatter(bad[:, 0], bad[:, 1], marker="x", color="tab:red", s=45, label="bad coffee (y = 0)")
ax.scatter(good[:, 0], good[:, 1], marker="x", color="tab:green", s=60, label="good coffee (y = 1)")
ax.scatter([200], [17], s=140, facecolors="none", edgecolors="black", lw=2)
ax.annotate("new example:\n200 C, 17 min", (200, 17), textcoords="offset points",
            xytext=(12, 10), fontsize=10)
ax.set_xlabel("roasting temperature (C)")
ax.set_ylabel("duration (minutes)")
ax.set_title("Coffee roasting: good only in the middle triangle")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("Charts/chart-coffee.png")
plt.close(fig)


# ---------- 8. Video 9: data shapes ----------
fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2))
panels = [("1 x 2 matrix\n(row vector)", [[200, 17]]),
          ("2 x 1 matrix\n(column vector)", [[200], [17]]),
          ("1D array\n(no rows/columns)", [[200, 17]])]
for ax, (title, vals) in zip(axes, panels):
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    rows = len(vals)
    cols_n = len(vals[0])
    w = 2.2 / cols_n
    h = 1.1 if rows == 1 else 0.85
    y0 = 1.9 if rows == 1 else 2.35
    for r in range(rows):
        for c in range(cols_n):
            x0 = 0.4 + c * w
            y = y0 - r * (h + 0.08)
            style = dict(facecolor="#fef9c3" if title.startswith("1D") else "#dbeafe",
                         edgecolor="black")
            ax.add_patch(Rectangle((x0, y - h), w - 0.08, h, **style))
            ax.text(x0 + (w - 0.08) / 2, y - h / 2, str(vals[r][c]),
                    ha="center", va="center", fontsize=12)
fig.suptitle("Same numbers, three different shapes - TensorFlow wants 2D matrices")
fig.tight_layout()
fig.savefig("Charts/chart-data-shapes.png")
plt.close(fig)


# ---------- 9. Video 16: matrix multiplication shapes ----------
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.5)
ax.axis("off")
def block(x, y, w, h, label, fc):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor="black", lw=1.5))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12)
block(0.4, 1.0, 1.6, 2.4, "$A^T$\n3 x 2", "#ffedd5")
ax.text(2.35, 2.2, "@", fontsize=16, ha="center", va="center")
block(2.9, 1.4, 3.2, 1.6, "$W$\n2 x 4", "#dbeafe")
ax.text(6.45, 2.2, "=", fontsize=16, ha="center", va="center")
block(7.0, 1.0, 3.2, 2.4, "$Z$\n3 x 4", "#dcfce7")
ax.annotate("inner dimensions must match:\n2 columns of $A^T$ = 2 rows of $W$",
            xy=(3.4, 1.35), xytext=(1.2, 0.15), fontsize=10,
            arrowprops=dict(arrowstyle="->", lw=1.2))
ax.annotate("output: rows of $A^T$ (3)\nx columns of $W$ (4)",
            xy=(8.6, 0.95), xytext=(7.3, 0.15), fontsize=10,
            arrowprops=dict(arrowstyle="->", lw=1.2))
ax.set_title("Matrix multiplication shape rule: (3 x 2) @ (2 x 4) = (3 x 4)")
fig.tight_layout()
fig.savefig("Charts/chart-matmul-shapes.png")
plt.close(fig)

print("charts written:", sorted(os.listdir("Charts")))
