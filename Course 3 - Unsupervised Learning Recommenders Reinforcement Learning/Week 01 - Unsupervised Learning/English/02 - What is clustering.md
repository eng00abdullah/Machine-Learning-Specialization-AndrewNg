# What is clustering

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 2 of 13 (4 min) — Arabic version: [[02 - What is clustering - عربي]]

## Supervised vs unsupervised

In supervised learning (for example binary classification with features $x_1$ and $x_2$), the training set has both the inputs $x$ and the labels $y$, so we can fit something like logistic regression or a neural network to learn a decision boundary.

In unsupervised learning we are only given $x$, with no labels $y$ at all. That is why the data is plotted as plain dots instead of two classes. Since there is no "right answer" to predict, we instead ask the algorithm to find some interesting structure in the data.

## Clustering

**Clustering** looks for one particular kind of structure: it tries to group the points into **clusters**, meaning groups of points that are similar to each other.

The chart below shows an unlabeled dataset that a clustering algorithm might split into two clusters.

![](../Charts/chart-clustering.png)

## Applications

- Grouping similar news articles together (for example, stories about pandas).
- Market segmentation: at DeepLearning.AI, learners were found to come for different reasons — growing their skills, developing their careers, or staying updated with AI and how it affects their field.
- DNA data: grouping individuals by genetic expression data to find people with similar traits.
- Astronomy: grouping bodies in space to work out which ones form a galaxy or another coherent structure.

Next we look at the most commonly used clustering algorithm, **K-means**.

## Try it yourself

1. A dataset has features but no labels. Is finding groups in it supervised or unsupervised learning? Why?
2. Think of one dataset from your own life where grouping similar items would be useful, even though nobody has labeled the groups.

## Links

- Previous: [[01 - Welcome]]
- Next: [[03 - K-means intuition]]
