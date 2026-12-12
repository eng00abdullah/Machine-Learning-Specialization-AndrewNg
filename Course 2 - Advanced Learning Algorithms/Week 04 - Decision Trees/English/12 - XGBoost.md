# XGBoost

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 12 of 14 (13 min) — Arabic version: [[12 - XGBoost - عربي]]

## Boosting: focus on what you get wrong

**XGBoost** (eXtreme Gradient Boosting) is today the most commonly used implementation of decision tree ensembles: fast, open source, and a frequent winner of machine learning competitions like Kaggle, alongside deep learning.

It modifies the bagging procedure. In bagging, every resampled training set picks examples with equal probability $1/m$. In **boosting**, after the first tree, examples that the trees so far misclassify become more likely to be picked. Each new tree focuses its attention on the examples the ensemble still gets wrong.

The analogy is deliberate practice: learning a piano piece goes faster if you practice the parts you play badly, instead of replaying the whole five-minute piece. The diagram below shows the boosting loop.

![](../Charts/chart-boosting.png)

## How it runs

1. Train tree 1 on a resampled set, as in bagging.
2. Run it on the original training set and mark which examples it gets right and wrong.
3. For tree 2, sample with higher probability on the misclassified examples.
4. Repeat $B$ times: when building tree $b$, upweight the examples that trees $1$ through $b-1$ still get wrong.

The exact math of how much to increase each probability is complex, but you do not need it to use the library. Two implementation notes: XGBoost actually assigns different **weights** to examples rather than literally resampling, which is more efficient, and it has built-in **regularization** to prevent overfitting plus good defaults for splitting and stopping criteria.

## Using it

```python
from xgboost import XGBClassifier

model = XGBClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

For regression, swap in `XGBRegressor` and the rest stays the same.

## Try it yourself

1. What is the key difference between bagging and boosting in how each new tree's training data is chosen?
2. Why does XGBoost use example weights instead of literally sampling with replacement?

## Links

- Previous: [[11 - Random forest algorithm]]
- Next: [[13 - When to use decision trees]]
