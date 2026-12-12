# Week 04 - Decision Trees
# (Course 2: Advanced Learning Algorithms)
# Entropy and information gain on the cat dataset (videos 3-4),
# a decision tree trained with sklearn (videos 1-2, 5), and a
# comparison of a single tree vs random forest vs gradient boosting
# (videos 9-12). XGBoost itself is not installed here, so sklearn's
# GradientBoostingClassifier stands in for the boosting idea.
# Run: ~/venvs/ml/bin/python week04_code.py
# Needs: pip install numpy scikit-learn

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# ---------- 1. Entropy and information gain on the cat dataset ----------
# Features: ear shape (1 = pointy), face shape (1 = round), whiskers (1 = present)
# Label: 1 = cat, 0 = not cat. The 10 examples from the videos:
# 5 cats, 5 dogs; ear split 4/5 vs 1/5 cats, face split 4/7 vs 1/3,
# whiskers split 3/4 vs 2/6.
X_cat = np.array([
    [1, 1, 1],
    [1, 1, 0],
    [1, 1, 1],
    [1, 1, 0],
    [1, 0, 1],
    [0, 0, 1],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 0, 0],
])
y_cat = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
feature_names = ["ear shape", "face shape", "whiskers"]


def entropy(labels):
    p1 = labels.mean()
    if p1 == 0 or p1 == 1:
        return 0.0
    p0 = 1 - p1
    return -p1 * np.log2(p1) - p0 * np.log2(p0)


def information_gain(X, y, j):
    left = y[X[:, j] == 1]
    right = y[X[:, j] == 0]
    w_left = len(left) / len(y)
    w_right = len(right) / len(y)
    return entropy(y) - (w_left * entropy(left) + w_right * entropy(right))


print("Cat dataset: 5 cats, 5 dogs, root entropy H(0.5) =", round(entropy(y_cat), 2))
for j, name in enumerate(feature_names):
    print(f"  information gain of splitting on {name}: "
          f"{information_gain(X_cat, y_cat, j):.2f}")
print("Highest information gain wins: ear shape, as in the video.\n")

# ---------- 2. Train a decision tree on the cat dataset ----------
tree = DecisionTreeClassifier(criterion="entropy", random_state=0)
tree.fit(X_cat, y_cat)
print("Decision tree learned by sklearn:")
print(export_text(tree, feature_names=feature_names))
print("Training accuracy:", accuracy_score(y_cat, tree.predict(X_cat)))
# Pointy ears, round face, whiskers present -> the example from video 1
print("Prediction for pointy / round / whiskers present:",
      "cat" if tree.predict([[1, 1, 1]])[0] == 1 else "not cat", "\n")

# ---------- 3. Single tree vs random forest vs boosting ----------
# A bigger tabular dataset: one tree is sensitive to the data,
# ensembles (bagging / boosting) are more robust.
X, y = make_classification(n_samples=2000, n_features=12, n_informative=8,
                           n_redundant=2, flip_y=0.05, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0)

models = {
    "Single decision tree": DecisionTreeClassifier(random_state=0),
    "Decision tree (max_depth=4)": DecisionTreeClassifier(
        max_depth=4, random_state=0),
    "Random forest (100 trees)": RandomForestClassifier(
        n_estimators=100, random_state=0),
    "Gradient boosting (XGBoost stand-in)": GradientBoostingClassifier(
        random_state=0),
}
print(f"Tabular dataset: {len(y_train)} train / {len(y_test)} test examples")
for name, model in models.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"  {name:38s} train acc = {train_acc:.3f}, test acc = {test_acc:.3f}")
print("\nThe unrestricted single tree memorizes the training set;")
print("the ensembles generalize better, which is the point of videos 9-12.")
