# Regression Trees

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 8 of 14 (10 min, optional) — Arabic version: [[08 - Regression Trees - عربي]]

## Predicting a number instead of a class

This optional video generalizes decision trees from classification to regression. Same three features (ear shape, face shape, whiskers), but now the target $y$ is the animal's weight — a number to predict.

## What the tree looks like

Suppose training chose: root splits on ear shape, both subtrees split on face shape. (Splitting on the same feature in both branches is perfectly fine.) Each leaf then predicts the **average weight** of the training examples that landed there. For example, the pointy-ears, round-face leaf contains four animals with weights including 7.2, 7.6, and 10.2; their average is 8.35, so that leaf predicts 8.35 lbs. The other leaves predict 9.2, 17.70, and 9.90 lbs.

The diagram below shows this regression tree with its leaf predictions.

![](../Charts/chart-regression-tree.png)

Prediction works as before: follow the decision nodes down to a leaf and output its value.

## Choosing splits: reduce variance, not entropy

Entropy measured impurity of labels; for regression we instead measure how spread out the $y$ values are, using **variance**. For the ear-shape split: the left subset's weights have variance 1.47 (they do not vary much), the right subset's (8.8, 15, 11, 18, 20) have variance 21.87. The weighted average variance after the split is $\frac{5}{10}(1.47) + \frac{5}{10}(21.87)$.

Just like information gain, we measure the **reduction in variance** versus the root. The variance of all 10 weights is 20.51, so:

- Ear shape: reduction $= 8.84$
- Face shape: reduction $= 0.64$
- Whiskers: reduction $= 6.22$

Ear shape gives the largest reduction, so it is chosen at the root — the same feature as in classification. Then recurse on each subset, always picking the split with the biggest variance reduction, until a stopping criterion is met.

## The pattern

Classification tree: choose splits to reduce entropy, leaves predict a class. Regression tree: choose splits to reduce variance, leaves predict the average of their training targets. Everything else — recursion, stopping criteria, prediction by walking down — is identical.

## Try it yourself

1. A leaf contains training weights 6, 8, and 10 lbs. What does it predict for a new example that lands there?
2. Root variance is 20.51 and a candidate split has weighted average variance 14.29. What is the reduction in variance, and how does it compare with ear shape's 8.84?

## Links

- Previous: [[07 - Continuous valued features]]
- Next: [[09 - Using multiple decision trees]]
