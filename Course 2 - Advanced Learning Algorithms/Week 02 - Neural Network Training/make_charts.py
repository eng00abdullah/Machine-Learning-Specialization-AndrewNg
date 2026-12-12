# Generates the charts/diagrams shown in the Week 02 videos
# (Course 2: Advanced Learning Algorithms).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)
os.makedirs("Charts", exist_ok=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------- 1. Video 3: sigmoid vs ReLU vs linear ----------
z = np.linspace(-5, 5, 400)
fig, axes = plt.subplots(1, 3, figsize=(8, 3.2), sharey=True)
for ax, y, title, color in [
    (axes[0], sigmoid(z), "sigmoid\n$g(z)=1/(1+e^{-z})$", "tab:blue"),
    (axes[1], np.maximum(0, z), "ReLU\n$g(z)=\\max(0,z)$", "tab:orange"),
    (axes[2], z, "linear\n$g(z)=z$", "tab:green"),
]:
    ax.plot(z, y, color=color, lw=2.5)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("z")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(-2, 5)
axes[0].set_ylabel("g(z)")
fig.suptitle("The three common activation functions", fontsize=12)
fig.tight_layout()
fig.savefig("Charts/chart-activations.png")
plt.close(fig)

# ---------- 2. Video 4: flat regions ----------
z = np.linspace(-8, 8, 600)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
axes[0].plot(z, sigmoid(z), color="tab:blue", lw=2.5)
axes[0].axvspan(-8, -4, color="tab:blue", alpha=0.12)
axes[0].axvspan(4, 8, color="tab:blue", alpha=0.12)
axes[0].text(-6, 0.55, "flat", ha="center", fontsize=10)
axes[0].text(6, 0.55, "flat", ha="center", fontsize=10)
axes[0].set_title("sigmoid: flat on both sides", fontsize=11)
axes[0].set_xlabel("z"); axes[0].set_ylabel("g(z)")
axes[1].plot(z, np.maximum(0, z), color="tab:orange", lw=2.5)
axes[1].axvspan(-8, 0, color="tab:orange", alpha=0.12)
axes[1].text(-4, 3.5, "flat", ha="center", fontsize=10)
axes[1].text(4, 3.5, "slope 1", ha="center", fontsize=10)
axes[1].set_title("ReLU: flat only on the left", fontsize=11)
axes[1].set_xlabel("z")
for ax in axes:
    ax.set_ylim(-0.5, 8)
fig.suptitle("Why ReLU usually learns faster in hidden layers", fontsize=12)
fig.tight_layout()
fig.savefig("Charts/chart-flat-regions.png")
plt.close(fig)

# ---------- 3. Video 5: linear layers collapse ----------
x = np.linspace(-3, 3, 200)
w1, b1, w2, b2, w3, b3 = 1.5, 0.5, -0.8, 1.0, 2.0, -0.5
a1 = w1 * x + b1
a2 = w2 * a1 + b2
a3 = w3 * a2 + b3
w_eq = w3 * w2 * w1
b_eq = w3 * (w2 * b1 + b2) + b3
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(x, a3, color="tab:blue", lw=3, label="3 linear layers composed")
ax.plot(x, w_eq * x + b_eq, color="tab:red", lw=2, ls="--",
        label=f"single line: {w_eq:.1f}x + {b_eq:.1f}")
ax.set_xlabel("x"); ax.set_ylabel("output")
ax.set_title("Linear function of a linear function is linear")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("Charts/chart-linear-collapse.png")
plt.close(fig)

# ---------- 4. Video 6: four-class data + regions ----------
centers = [(-2, 2), (2, 2), (-2, -2), (2, -2)]
markers = ["o", "x", "^", "s"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
fig, ax = plt.subplots(figsize=(7, 5))
gx, gy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-4, 4, 200))
d = np.stack([(gx - cx) ** 2 + (gy - cy) ** 2 for cx, cy in centers])
ax.contourf(gx, gy, np.argmin(d, axis=0), levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
            colors=colors, alpha=0.13)
for k, (cx, cy) in enumerate(centers):
    pts = rng.normal([cx, cy], 0.75, size=(45, 2))
    ax.scatter(pts[:, 0], pts[:, 1], marker=markers[k], color=colors[k],
               label=f"class {k+1}", s=45)
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_title("Multiclass: boundaries carve the space into 4 regions")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("Charts/chart-multiclass.png")
plt.close(fig)

# ---------- 5. Video 7: softmax scores to probabilities ----------
zvals = np.array([2.0, 1.0, 0.5, -1.0])
probs = np.exp(zvals) / np.exp(zvals).sum()
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
axes[0].bar(range(1, 5), zvals, color="tab:gray")
axes[0].set_xlabel("class j"); axes[0].set_ylabel("$z_j$")
axes[0].set_title("raw scores $z_j$")
axes[1].bar(range(1, 5), probs, color="tab:blue")
for j, p in enumerate(probs, 1):
    axes[1].text(j, p + 0.02, f"{p:.2f}", ha="center", fontsize=10)
axes[1].set_xlabel("class j"); axes[1].set_ylabel("$a_j = P(y=j)$")
axes[1].set_ylim(0, 0.75)
axes[1].set_title("softmax probabilities (sum to 1)")
fig.tight_layout()
fig.savefig("Charts/chart-softmax.png")
plt.close(fig)

# ---------- 6. Video 10: multiclass vs multi-label ----------
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
axes[0].bar(["0", "1", "2", "...", "9"], [0.02, 0.03, 0.05, 0.10, 0.80],
            color="tab:blue")
axes[0].set_ylabel("probability")
axes[0].set_ylim(0, 1)
axes[0].set_title("multiclass (softmax)\none label, sums to 1", fontsize=10)
axes[1].bar(["car", "bus", "pedestrian"], [0.95, 0.05, 0.88],
            color="tab:orange")
axes[1].set_ylim(0, 1)
axes[1].set_title("multi-label (sigmoid each)\nseveral labels at once", fontsize=10)
fig.tight_layout()
fig.savefig("Charts/chart-multilabel.png")
plt.close(fig)

# ---------- 7. Video 11: gradient descent vs Adam paths ----------
# Ill-conditioned quadratic bowl J = 0.5*(x^2 + 12*y^2)
def grad(p):
    return np.array([p[0], 12 * p[1]])

def run(opt, steps=60):
    p = np.array([3.0, 1.0]); path = [p.copy()]
    m = np.zeros(2); v = np.zeros(2)
    for t in range(1, steps + 1):
        g = grad(p)
        if opt == "gd-small":
            p = p - 0.02 * g
        elif opt == "gd-big":
            p = p - 0.15 * g
        else:  # Adam
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g ** 2
            mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
            p = p - 0.25 * mh / (np.sqrt(vh) + 1e-8)
        path.append(p.copy())
    return np.array(path)

gx, gy = np.meshgrid(np.linspace(-3.4, 3.4, 200), np.linspace(-1.4, 1.4, 200))
J = 0.5 * (gx ** 2 + 12 * gy ** 2)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.contour(gx, gy, J, levels=[0.2, 0.8, 2, 4, 7, 11], colors="gray", linewidths=0.8)
for opt, color, lab in [("gd-small", "tab:blue", "gradient descent, alpha too small"),
                        ("gd-big", "tab:red", "gradient descent, alpha too big (oscillates)"),
                        ("adam", "tab:green", "Adam (per-parameter rates)")]:
    path = run(opt)
    ax.plot(path[:, 0], path[:, 1], "o-", color=color, ms=3, lw=1.6, label=lab)
ax.plot(0, 0, "*", color="black", ms=16, label="minimum")
ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
ax.set_title("Adam adapts the learning rate per parameter")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("Charts/chart-adam.png")
plt.close(fig)

# ---------- 8. Video 12: EKG convolutional windows ----------
t = np.arange(100)
signal = np.exp(-((t % 25) - 8) ** 2 / 6) * 1.0 - np.exp(-((t % 25) - 13) ** 2 / 3) * 0.35
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(t + 1, signal, color="black", lw=1.6, label="EKG signal (100 inputs)")
starts = list(range(1, 82, 10))
for k, s in enumerate(starts):
    ax.axvspan(s, s + 19, alpha=0.10, color=plt.cm.tab10(k))
    ax.text(s + 9.5, 1.12, f"unit {k+1}", ha="center", fontsize=7.5,
            color=plt.cm.tab10(k))
ax.set_xlim(1, 100); ax.set_ylim(-0.55, 1.3)
ax.set_xlabel("input index"); ax.set_ylabel("voltage")
ax.set_title("Convolutional layer: each unit sees a window of 20 inputs")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("Charts/chart-conv-windows.png")
plt.close(fig)

# ---------- 9. Video 13: derivative as tangent slope ----------
w = np.linspace(-4, 4, 400)
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.plot(w, w ** 2, color="tab:blue", lw=2.5, label="$J(w)=w^2$")
for w0, color in [(-3, "tab:red"), (2, "tab:green"), (3, "tab:orange")]:
    xs = np.linspace(w0 - 1.1, w0 + 1.1, 10)
    ax.plot(xs, w0 ** 2 + 2 * w0 * (xs - w0), color=color, lw=2,
            label=f"tangent at w={w0}: slope {2*w0}")
    ax.plot(w0, w0 ** 2, "o", color=color, ms=7)
ax.set_xlabel("w"); ax.set_ylabel("J(w)")
ax.set_title("Derivative = slope of the tangent line")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("Charts/chart-derivative.png")
plt.close(fig)

# ---------- 10. Video 14: computation graph ----------
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
nodes = {
    "w=2": (0.8, 3.6), "x=-2": (0.8, 1.4), "c=wx=-4": (3.0, 2.5),
    "b=8": (3.0, 4.2), "a=c+b=4": (5.2, 2.5), "y=2": (5.2, 0.8),
    "d=a-y=2": (7.3, 2.5), "J=1/2 d^2=2": (9.2, 2.5),
}
for lab, (cx, cy) in nodes.items():
    ax.add_patch(Circle((cx, cy), 0.62, facecolor="#dbeafe",
                        edgecolor="tab:blue", lw=1.6))
    ax.text(cx, cy, lab, ha="center", va="center", fontsize=8)
edges = [("w=2", "c=wx=-4"), ("x=-2", "c=wx=-4"), ("c=wx=-4", "a=c+b=4"),
         ("b=8", "a=c+b=4"), ("a=c+b=4", "d=a-y=2"), ("y=2", "d=a-y=2"),
         ("d=a-y=2", "J=1/2 d^2=2")]
for a, b in edges:
    ax.annotate("", xy=(nodes[b][0] - 0.62, nodes[b][1]),
                xytext=(nodes[a][0] + 0.62, nodes[a][1]),
                arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(5, 4.75, "forward prop: left to right", ha="center", fontsize=11,
        weight="bold")
ax.text(1.9, 0.25, "dJ/dw = -4", ha="center", fontsize=10, color="tab:red")
ax.text(4.1, 0.25, "dJ/db = 2", ha="center", fontsize=10, color="tab:red")
ax.text(6.25, 3.6, "dJ/da = 2", ha="center", fontsize=10, color="tab:red")
ax.text(8.25, 3.6, "dJ/dd = 2", ha="center", fontsize=10, color="tab:red")
ax.text(5, -0.25, "backprop: right to left (red = derivatives)",
        ha="center", fontsize=11, weight="bold", color="tab:red")
fig.tight_layout()
fig.savefig("Charts/chart-computation-graph.png")
plt.close(fig)

print("charts done:", sorted(os.listdir("Charts")))
