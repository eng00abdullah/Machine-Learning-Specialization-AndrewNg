# Cheat Sheet - Week 04: Decision Trees

Course: Advanced Learning Algorithms (Andrew Ng, Coursera)

## The model

A decision tree classifies by walking from the **root node** down through **decision nodes** (each tests one feature, go left or right) to a **leaf node**, which makes the prediction. Cat example: 10 examples, 5 cats / 5 dogs, features ear shape (pointy/floppy), face shape (round/not round), whiskers (present/absent).

## Entropy (impurity)

With $p_1$ = fraction of positive examples and $p_0 = 1 - p_1$:

$$H(p_1) = -p_1 \log_2(p_1) - p_0 \log_2(p_0)$$

- $H = 0$: pure (all one class). $H = 1$: 50/50 mix, most impure.
- Examples: 3/3 cats/dogs $H = 1$; 5 cats 1 dog $H \approx 0.65$; 2 cats 4 dogs $H \approx 0.92$.
- Convention: $0 \log 0 = 0$. Gini is a similar impurity criterion offered by libraries.

## Information gain (choosing a split)

$$\text{IG} = H(p_1^{root}) - \left[ w^{left} H(p_1^{left}) + w^{right} H(p_1^{right}) \right]$$

$w$ = fraction of examples going each way. Pick the feature with the **highest** information gain. Cat root node: ear shape 0.28, whiskers 0.12, face shape 0.03 → split on ear shape.

## Building the tree (recursive)

Split at the root, then recursively build subtrees on the left and right subsets. Stop splitting when:

- Node is 100% one class (entropy 0)
- Maximum depth would be exceeded (root = depth 0)
- Information gain below a threshold
- Number of examples in the node below a threshold (leaf predicts majority class)

Bigger trees fit more complex functions but overfit more; libraries have good defaults.

## Feature types

- **Categorical with $k$ values** → one-hot encoding: $k$ binary features, exactly one is 1. Also feeds neural networks / logistic regression.
- **Continuous** → split on "feature $\le$ threshold"; try midpoints between sorted values (10 examples → 9 thresholds), keep the threshold with highest information gain, compare against other features. Weight example: $\le 8$ IG 0.24, $\le 9$ IG 0.61, $\le 13$ IG 0.40.

## Regression trees (optional)

Leaves predict the **average** of their training targets. Choose splits by **reduction in variance** instead of entropy: root variance 20.51; ear shape reduction 8.84, whiskers 6.22, face shape 0.64 → ear shape. Leaf predictions in the example: 8.35, 9.2, 17.70, 9.90 lbs.

## Ensembles

A single tree is sensitive: changing one example can change the root split and the whole tree. A **tree ensemble** trains many trees and takes a majority vote.

**Sampling with replacement**: draw $m$ examples from the $m$ training examples, putting each back after picking. Repeats and omissions happen; the new set is similar but different.

**Bagging / random forest**: repeat $B$ times — resample, train a tree — then vote. $B \approx 100$ is typical; larger never hurts but gains flatten. Random forest adds: at each node, choose the split only from a random subset of $k$ of the $n$ features, typically $k = \sqrt{n}$.

**Boosting / XGBoost**: each new tree focuses on examples the previous trees misclassify (deliberate practice). XGBoost = eXtreme Gradient Boosting: fast, open source, built-in regularization, example weights instead of literal resampling, great defaults. `XGBClassifier` for classification, `XGBRegressor` for regression.

## Trees vs neural networks

| | Decision trees / ensembles | Neural networks |
|---|---|---|
| Tabular (structured) data | Excellent; try XGBoost first | Competitive |
| Unstructured (image/audio/text) | Not recommended | Preferred |
| Training speed | Fast → quick iteration | Can be slow |
| Interpretability | Small single tree yes; big ensemble no | No |
| Transfer learning | No | Yes, important with little data |
| Systems of models | Train one tree at a time | Train jointly with gradient descent |

## Code check (week04_code.py)

Entropy/IG on the cat data reproduces the video: ear 0.28, face 0.03, whiskers 0.12. On a 2000-example tabular dataset: single tree test accuracy 0.837, depth-4 tree 0.857, random forest (100 trees) 0.902, gradient boosting 0.903.
