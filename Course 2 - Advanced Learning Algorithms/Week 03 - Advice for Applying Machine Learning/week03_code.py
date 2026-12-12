# Week 03 - Advice for Applying Machine Learning
# (Course 2: Advanced Learning Algorithms)
# Diagnostics in code: train/CV/test model selection over polynomial
# degree and lambda (videos 2-5), learning curves (video 7), and
# precision/recall/F1 on an imbalanced dataset (videos 16-17).
# Run: ~/venvs/ml/bin/python week03_code.py
# Needs: pip install numpy scikit-learn

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(0)

# ---------- 1. Train / CV / test split and model selection ----------
# Smooth nonlinear relationship plus noise, like the housing examples.
x = np.sort(rng.uniform(0, 10, 160))
y = 2 + 1.5 * x + 2.2 * np.sin(x) + rng.normal(0, 1.3, len(x))
idx = rng.permutation(len(x))
train_i, cv_i, test_i = idx[:96], idx[96:128], idx[128:]  # 60/20/20
Xtr, ytr = x[train_i, None], y[train_i]
Xcv, ycv = x[cv_i, None], y[cv_i]
Xte, yte = x[test_i, None], y[test_i]
print(f"Regression split: train={len(ytr)}, cv={len(ycv)}, test={len(yte)}")


def poly_model(degree, alpha):
    return make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def half_mse(model, X, y_true):
    return np.mean((model.predict(X) - y_true) ** 2) / 2


print("\nDegree sweep (lambda=0.1): degree  J_train  J_cv")
degree_rows = []
for degree in range(1, 13):
    model = poly_model(degree, 0.1).fit(Xtr, ytr)
    row = (degree, half_mse(model, Xtr, ytr), half_mse(model, Xcv, ycv))
    degree_rows.append(row)
    print(f"  {degree:2d}        {row[1]:.3f}    {row[2]:.3f}")
best_degree = min(degree_rows, key=lambda r: r[2])[0]
print(f"Best degree by J_cv: {best_degree}")

print(f"\nLambda sweep at degree {best_degree}: lambda  J_train  J_cv")
lambda_rows = []
for lam in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
    model = poly_model(best_degree, lam).fit(Xtr, ytr)
    row = (lam, half_mse(model, Xtr, ytr), half_mse(model, Xcv, ycv))
    lambda_rows.append(row)
    print(f"  {lam:<7g} {row[1]:.3f}    {row[2]:.3f}")
best_lambda = min(lambda_rows, key=lambda r: r[2])[0]
print(f"Best lambda by J_cv: {best_lambda:g}")

final_model = poly_model(best_degree, best_lambda).fit(Xtr, ytr)
print(f"Final model (degree={best_degree}, lambda={best_lambda:g}): "
      f"J_train={half_mse(final_model, Xtr, ytr):.3f}, "
      f"J_cv={half_mse(final_model, Xcv, ycv):.3f}, "
      f"J_test={half_mse(final_model, Xte, yte):.3f}")
print("Test set is touched only once, after selection on CV.")

# ---------- 2. Learning curves: would more data help? ----------
print("\nLearning curve (degree 6, lambda=0.1): m  J_train  J_cv")
for m in [10, 20, 40, 60, 80, 96]:
    model = poly_model(6, 0.1).fit(Xtr[:m], ytr[:m])
    print(f"  {m:3d}  {half_mse(model, Xtr[:m], ytr[:m]):.3f}    "
          f"{half_mse(model, Xcv, ycv):.3f}")
print("Reading it: J_train rises and J_cv falls as m grows; if the gap")
print("is still large at full m, more data is likely to help (variance).")
print("If both meet at a high error, that is bias: more data will not fix it.")

# ---------- 3. Skewed data: accuracy trap, precision/recall/F1 ----------
Xc, yc = make_classification(
    n_samples=6000, n_features=8, n_informative=5, n_redundant=1,
    weights=[0.97, 0.03], flip_y=0.01, random_state=7)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
    Xc, yc, test_size=0.35, stratify=yc, random_state=7)
print(f"\nImbalanced classification: {len(yc_te)} test examples, "
      f"{yc_te.sum()} positives ({100 * yc_te.mean():.1f}%)")

always_zero = np.zeros_like(yc_te)
print(f"Always predict 0: accuracy={accuracy_score(yc_te, always_zero):.3f}, "
      f"recall={recall_score(yc_te, always_zero, zero_division=0):.3f} "
      "(accurate and useless)")

clf = make_pipeline(StandardScaler(),
                    LogisticRegression(max_iter=1000)).fit(Xc_tr, yc_tr)
scores = clf.predict_proba(Xc_te)[:, 1]
print("\nthreshold  accuracy  precision  recall  F1")
for threshold in [0.3, 0.5, 0.7, 0.9]:
    pred = (scores >= threshold).astype(int)
    print(f"  {threshold:.1f}      {accuracy_score(yc_te, pred):.3f}     "
          f"{precision_score(yc_te, pred, zero_division=0):.3f}      "
          f"{recall_score(yc_te, pred, zero_division=0):.3f}   "
          f"{f1_score(yc_te, pred, zero_division=0):.3f}")
print("Raising the threshold raises precision and lowers recall;")
print("F1 = 2PR/(P+R) balances the two, emphasizing whichever is lower.")
