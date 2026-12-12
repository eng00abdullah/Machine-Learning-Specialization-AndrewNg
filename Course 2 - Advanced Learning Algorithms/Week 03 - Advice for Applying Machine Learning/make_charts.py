# Generates the charts/diagrams shown in the Week 03 videos
# (Course 2: Advanced Learning Algorithms).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)
os.makedirs("Charts", exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"Charts/{name}")
    plt.close(fig)


# Shared synthetic regression data: a smooth curve plus noise.
x_all = np.sort(rng.uniform(0, 10, 160))
y_all = 2 + 1.5 * x_all + 2.2 * np.sin(x_all) + rng.normal(0, 1.3, len(x_all))
idx = rng.permutation(len(x_all))
train_i, cv_i, test_i = idx[:96], idx[96:128], idx[128:]
Xtr, ytr = x_all[train_i, None], y_all[train_i]
Xcv, ycv = x_all[cv_i, None], y_all[cv_i]
Xte, yte = x_all[test_i, None], y_all[test_i]
grid = np.linspace(0, 10, 300)[:, None]


def poly_model(degree, alpha=1e-6):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False),
                         StandardScaler(), Ridge(alpha=alpha))


def mse(model, X, y):
    return np.mean((model.predict(X) - y) ** 2) / 2


# ---------- 1. Video 2: fitting train well is not generalizing ----------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.scatter(Xtr, ytr, s=28, color="tab:blue", label="training examples")
ax.scatter(Xte, yte, s=42, marker="x", color="tab:red", label="test examples")
for degree, color in [(1, "tab:orange"), (3, "tab:green"), (10, "tab:purple")]:
    model = poly_model(degree).fit(Xtr, ytr)
    ax.plot(grid, model.predict(grid), color=color, lw=2.2,
            label=f"degree {degree}")
ax.set_xlabel("house size (scaled units)")
ax.set_ylabel("price")
ax.set_ylim(-2, 24)
ax.set_title("A flexible model can fit training data and still generalize badly")
ax.legend(fontsize=8, ncol=2)
save(fig, "chart-model-evaluation.png")

# ---------- 2. Video 3: choose complexity on CV, report on test ----------
degrees = np.arange(1, 13)
j_train, j_cv = [], []
for degree in degrees:
    model = poly_model(degree, alpha=0.1).fit(Xtr, ytr)
    j_train.append(mse(model, Xtr, ytr))
    j_cv.append(mse(model, Xcv, ycv))
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(degrees, j_train, "o-", color="tab:blue", label="$J_{train}$")
ax.plot(degrees, j_cv, "o-", color="tab:red", label="$J_{cv}$")
best = degrees[int(np.argmin(j_cv))]
ax.axvline(best, color="gray", ls="--", lw=1.2)
ax.annotate(f"choose degree {best}\nby lowest $J_{{cv}}$",
            xy=(best, min(j_cv)), xytext=(best + 1.2, min(j_cv) + 1.2),
            arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("polynomial degree d")
ax.set_ylabel("average squared error / 2")
ax.set_title("Model selection uses cross-validation error")
ax.legend()
save(fig, "chart-model-selection.png")

# ---------- 3. Video 4: bias/variance diagnosis ----------
complexity = np.linspace(1, 10, 200)
jtr_curve = 8 * np.exp(-0.45 * complexity) + 0.35
jcv_curve = 8 * np.exp(-0.45 * complexity) + 0.35 + 0.055 * (complexity - 4.5) ** 2
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(complexity, jtr_curve, color="tab:blue", lw=2.5, label="$J_{train}$")
ax.plot(complexity, jcv_curve, color="tab:red", lw=2.5, label="$J_{cv}$")
ax.axvspan(1, 3.4, color="tab:orange", alpha=0.13)
ax.axvspan(6.4, 10, color="tab:purple", alpha=0.13)
ax.text(2.2, 6.8, "high bias\nboth errors high", ha="center", fontsize=10)
ax.text(8.2, 6.8, "high variance\nlarge gap", ha="center", fontsize=10)
ax.text(4.9, 1.0, "just right", ha="center", fontsize=10)
ax.set_xlabel("model complexity (for example polynomial degree)")
ax.set_ylabel("error")
ax.set_title("Diagnosing bias and variance from train/CV error")
ax.legend()
save(fig, "chart-bias-variance.png")

# ---------- 4. Video 5: lambda sweep ----------
lambdas = np.logspace(-5, 3, 25)
j_train, j_cv = [], []
for lam in lambdas:
    model = poly_model(8, alpha=lam).fit(Xtr, ytr)
    j_train.append(mse(model, Xtr, ytr))
    j_cv.append(mse(model, Xcv, ycv))
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.semilogx(lambdas, j_train, "o-", color="tab:blue", label="$J_{train}$")
ax.semilogx(lambdas, j_cv, "o-", color="tab:red", label="$J_{cv}$")
best_lam = lambdas[int(np.argmin(j_cv))]
ax.axvline(best_lam, color="gray", ls="--")
ax.annotate(f"best $\\lambda$ here\n{best_lam:.3g}", xy=(best_lam, min(j_cv)),
            xytext=(best_lam * 8, min(j_cv) + 0.7),
            arrowprops=dict(arrowstyle="->"))
ax.text(2e-5, max(j_cv) * 0.82, "lambda too small\nhigh variance", fontsize=10)
ax.text(20, max(j_cv) * 0.82, "lambda too large\nhigh bias", fontsize=10)
ax.set_xlabel("regularization parameter lambda (log scale)")
ax.set_ylabel("error")
ax.set_title("Choose lambda by cross-validation error")
ax.legend()
save(fig, "chart-regularization-lambda.png")

# ---------- 5. Video 6: baseline gaps (speech example) ----------
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4), sharey=True)
scenarios = [
    ("Near human level", [10.6, 10.8, 14.8], "avoidable bias 0.2\ngap to CV 4.0"),
    ("High bias + variance", [10.6, 15.0, 19.7], "avoidable bias 4.4\ngap to CV 4.7"),
]
for ax, (title, vals, note) in zip(axes, scenarios):
    bars = ax.bar(["baseline\n(human)", "training", "CV"], vals,
                  color=["tab:gray", "tab:blue", "tab:red"])
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}%",
                ha="center", fontsize=10)
    ax.set_title(title)
    ax.text(1, 21.5, note, ha="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="tab:orange"))
    ax.set_ylim(0, 25)
axes[0].set_ylabel("error (%)")
fig.suptitle("Compare training error with a baseline, not with zero")
save(fig, "chart-baseline-gaps.png")

# ---------- 6. Video 7: learning curves ----------
m = np.array([5, 10, 20, 40, 80, 160, 320, 640, 1000])
bias_train = 7.5 - 2.2 * (1 - np.exp(-m / 80))
bias_cv = 8.2 - 2.6 * (1 - np.exp(-m / 80))
var_train = 0.4 + 5.5 * np.exp(-m / 90)
var_cv = 1.2 + 8.5 * np.exp(-m / 150)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4), sharey=True)
for ax, tr, cv, title, note in [
    (axes[0], bias_train, bias_cv, "High bias", "curves meet high:\nmore data will not fix it"),
    (axes[1], var_train, var_cv, "High variance", "large gap that shrinks:\nmore data can help"),
]:
    ax.plot(m, tr, "o-", color="tab:blue", label="$J_{train}$")
    ax.plot(m, cv, "o-", color="tab:red", label="$J_{cv}$")
    ax.set_xscale("log")
    ax.set_xlabel("training set size m")
    ax.set_title(title)
    ax.text(0.97, 0.93, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray"))
    ax.legend(fontsize=9)
axes[0].set_ylabel("error")
fig.suptitle("Learning curves: error versus training set size")
save(fig, "chart-learning-curves.png")

# ---------- 7. Video 9: bigger network + regularization ----------
size = np.array([1, 2, 4, 8, 16, 32, 64])
small_train = np.array([9.5, 8.7, 7.8, 6.9, 6.2, 5.8, 5.6])
small_cv = np.array([10.2, 9.6, 8.8, 8.1, 7.7, 7.5, 7.4])
large_train = np.array([8.8, 7.2, 5.4, 3.7, 2.3, 1.3, 0.7])
large_cv_reg = np.array([9.4, 8.2, 6.7, 5.4, 4.5, 3.9, 3.6])
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(size, small_train, "o--", color="tab:blue", label="small net $J_{train}$")
ax.plot(size, small_cv, "o--", color="tab:red", label="small net $J_{cv}$")
ax.plot(size, large_train, "o-", color="tab:blue", label="large net $J_{train}$")
ax.plot(size, large_cv_reg, "o-", color="tab:red",
        label="large net + regularization $J_{cv}$")
ax.set_xscale("log", base=2)
ax.set_xlabel("network size (relative units)")
ax.set_ylabel("error")
ax.set_title("Larger networks reduce bias; regularize to control variance")
ax.legend(fontsize=8)
save(fig, "chart-nn-bias-variance.png")

# ---------- 8. Video 10: iterative loop ----------
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
boxes = [
    ("Choose\narchitecture", 1.7, 4.7), ("Train\nmodel", 5.0, 4.7),
    ("Diagnostics:\nbias / variance /\nerror analysis", 8.3, 4.7),
    ("Decide next\nchange", 5.0, 1.5),
]
for text, cx, cy in boxes:
    ax.add_patch(FancyBboxPatch((cx - 1.25, cy - 0.75), 2.5, 1.5,
                                boxstyle="round,pad=0.08",
                                facecolor="#dbeafe", edgecolor="tab:blue", lw=1.6))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=11)
for start, end in [((3.0, 4.7), (3.7, 4.7)), ((6.3, 4.7), (7.0, 4.7)),
                   ((8.3, 3.9), (6.2, 2.0)), ((3.8, 2.0), (1.9, 3.9))]:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->",
                                 mutation_scale=18, lw=1.8, color="tab:blue"))
ax.text(5, 5.85, "Machine learning development is an iterative loop",
        ha="center", fontsize=13, weight="bold")
save(fig, "chart-iterative-loop.png")

# ---------- 9. Video 11: error analysis counts ----------
labels = ["pharmaceutical\nspam", "phishing", "unusual\nrouting",
          "deliberate\nmisspellings", "other"]
counts = [21, 18, 7, 3, 51]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
bars = ax.bar(labels, counts, color=["tab:red", "tab:orange", "tab:blue",
                                     "tab:gray", "lightgray"])
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, count + 1, str(count),
            ha="center", fontsize=11)
ax.set_ylabel("count among 100 misclassified CV emails")
ax.set_ylim(0, 58)
ax.set_title("Error analysis: fix the biggest error category first")
save(fig, "chart-error-analysis.png")

# ---------- 10. Video 12: data augmentation idea ----------
fig, axes = plt.subplots(1, 4, figsize=(8.5, 3.2))
# A simple digit-like stroke pattern transformed four ways.
base = np.zeros((20, 20))
base[3:17, 6:9] = 1
base[3:6, 6:15] = 1
base[9:12, 6:14] = 1
base[14:17, 6:15] = 1
variants = [base, np.roll(base, 2, axis=1), np.fliplr(base),
            np.clip(base + rng.normal(0, 0.18, base.shape), 0, 1)]
for ax, img, title in zip(axes, variants,
                          ["original", "shifted", "mirrored", "noisy"]):
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Data augmentation creates realistic variations with the same label")
save(fig, "chart-data-augmentation.png")

# ---------- 11. Video 13: transfer learning ----------
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.4); ax.axis("off")
for row, y0, out_units, title in [
    (0, 3.7, "1000 outputs", "Pre-train on large dataset"),
    (1, 1.1, "10 outputs", "Fine-tune on your small dataset"),
]:
    ax.text(0.7, y0 + 1.32, title, fontsize=11, weight="bold")
    for i in range(4):
        x0 = 0.7 + i * 1.75
        ax.add_patch(Rectangle((x0, y0), 1.35, 1.15,
                               facecolor="#dbeafe" if row == 0 or i < 4 else "#dcfce7",
                               edgecolor="tab:blue", lw=1.4))
        ax.text(x0 + 0.675, y0 + 0.575, f"layer {i+1}\nW,b",
                ha="center", va="center", fontsize=9)
        ax.annotate("", xy=(x0 + 1.55, y0 + 0.575),
                    xytext=(x0 + 1.35, y0 + 0.575),
                    arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.add_patch(Rectangle((7.9, y0), 1.65, 1.15,
                           facecolor="#fee2e2" if row == 0 else "#dcfce7",
                           edgecolor="tab:red" if row == 0 else "tab:green", lw=1.4))
    ax.text(8.725, y0 + 0.575, out_units, ha="center", va="center", fontsize=10)
ax.annotate("copy early layers", xy=(3.5, 2.62), xytext=(3.5, 3.55),
            ha="center", arrowprops=dict(arrowstyle="->", lw=1.8, color="tab:green"))
ax.text(8.7, 2.75, "replace output", ha="center", fontsize=10, color="tab:red")
ax.set_title("Transfer learning: reuse features, replace the output layer",
             fontsize=13, weight="bold")
save(fig, "chart-transfer-learning.png")

# ---------- 12. Video 14: full project cycle ----------
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
steps = ["Scope\nproject", "Collect\ndata", "Train\nmodel",
         "Deploy", "Monitor &\nmaintain"]
for i, text in enumerate(steps):
    cx = 1.1 + i * 1.95
    ax.add_patch(FancyBboxPatch((cx - 0.82, 2.6), 1.64, 1.5,
                                boxstyle="round,pad=0.06",
                                facecolor="#dbeafe", edgecolor="tab:blue", lw=1.5))
    ax.text(cx, 3.35, text, ha="center", va="center", fontsize=10.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(cx + 1.05, 3.35), xytext=(cx + 0.85, 3.35),
                    arrowprops=dict(arrowstyle="->", lw=1.7))
ax.annotate("", xy=(1.1, 2.35), xytext=(8.9, 2.35),
            arrowprops=dict(arrowstyle="->", lw=1.7, color="tab:red",
                            connectionstyle="arc3,rad=0.18"))
ax.text(5, 1.35, "monitoring finds drift or new errors: collect more data and repeat",
        ha="center", fontsize=10.5, color="tab:red")
ax.text(5, 5.35, "The full cycle of a machine learning project",
        ha="center", fontsize=13, weight="bold")
save(fig, "chart-project-cycle.png")

# ---------- 13. Video 16: accuracy trap on skewed data ----------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
models = ["always predict 0", "learning algorithm", "another algorithm"]
accuracy = [99.5, 99.0, 99.6]
recall = [0, 60, 35]
xpos = np.arange(len(models))
bars = ax.bar(xpos - 0.2, accuracy, width=0.4, color="tab:gray", label="accuracy (%)")
ax2 = ax.twinx()
bars2 = ax2.bar(xpos + 0.2, recall, width=0.4, color="tab:red", label="recall (%)")
ax.set_xticks(xpos, models)
ax.set_ylim(97.5, 100.2)
ax2.set_ylim(0, 100)
ax.set_ylabel("accuracy (%)")
ax2.set_ylabel("recall (%)")
for bar, val in zip(bars, accuracy):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.1f}%",
            ha="center", fontsize=10)
for bar, val in zip(bars2, recall):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val}%",
             ha="center", fontsize=10)
ax.set_title("On skewed data, accuracy can reward a useless model")
lines = [bars, bars2]
ax.legend(lines, ["accuracy", "recall"], loc="lower left", fontsize=9)
save(fig, "chart-skewed-accuracy.png")

# ---------- 14. Video 17: precision/recall tradeoff ----------
Xc, yc = make_classification(n_samples=4000, n_features=8, n_informative=5,
                             n_redundant=1, weights=[0.97, 0.03],
                             flip_y=0.01, random_state=7)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
    Xc, yc, test_size=0.35, stratify=yc, random_state=7)
clf = make_pipeline(StandardScaler(),
                    LogisticRegression(max_iter=1000)).fit(Xc_tr, yc_tr)
scores = clf.predict_proba(Xc_te)[:, 1]
precision, recall, thresholds = precision_recall_curve(yc_te, scores)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(recall, precision, color="tab:blue", lw=2.5)
for target in [0.3, 0.5, 0.7, 0.9]:
    pred = scores >= target
    tp = np.sum(pred & (yc_te == 1)); fp = np.sum(pred & (yc_te == 0))
    fn = np.sum((~pred) & (yc_te == 1))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    ax.plot(rec, prec, "o", color="tab:red", ms=7)
    ax.annotate(f"threshold {target:.1f}", (rec, prec),
                xytext=(6, 6), textcoords="offset points", fontsize=9)
ax.set_xlabel("recall")
ax.set_ylabel("precision")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_title("Raising the threshold trades recall for precision")
save(fig, "chart-precision-recall.png")

print("charts written:", len([f for f in os.listdir('Charts') if f.endswith('.png')]))
