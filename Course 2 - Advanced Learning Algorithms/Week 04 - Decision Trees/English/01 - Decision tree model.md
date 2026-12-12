# Decision tree model

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 1 of 14 (8 min) — Arabic version: [[01 - Decision tree model - عربي]]

## Why decision trees

Decision trees and tree ensembles are powerful, widely used, and often win machine learning competitions. They get less attention in academia than neural networks, but they are well worth having in your toolbox.

## The running example: cat classification

You run a cat adoption center and want a classifier that tells whether an animal is a cat. The training set has 10 examples — 5 cats and 5 dogs — with three features:

- Ear shape: pointy or floppy
- Face shape: round or not round
- Whiskers: present or absent

The label $y$ is 1 for cat, 0 for not cat, so this is binary classification. The features are **categorical**: they take only a few discrete values (here, two each). Features with more values, and continuous-valued features, come later this week.

## What a decision tree model looks like

A trained model is a tree. To classify a new example — say pointy ears, round face, whiskers present — you start at the top and follow the branches:

1. **Root node** (top): ear shape. Pointy, so go left.
2. Next node: face shape. Round, so go down to a leaf.
3. The leaf predicts: cat.

The diagram below shows this tree and the path a new example takes through it.

![](../Charts/chart-cat-tree.png)

Terminology:

- **Root node**: the topmost node.
- **Decision nodes**: the ovals. Each looks at one feature and decides whether you go left or right.
- **Leaf nodes**: the boxes at the bottom. They make the prediction.

Yes, the root is at the top and the leaves at the bottom — think of a hanging plant.

## Many possible trees

For the same data you could build many different trees: split on whiskers first instead of ear shape, use different features in different orders, and so on. Some will do better on the training set and, hopefully, generalize better to cross-validation and test data. The job of the **decision tree learning algorithm** is to pick, out of all possible trees, one that does well on the training set and generalizes well. How it chooses is the next video.

## Try it yourself

1. In the tree above, what does the model predict for an animal with floppy ears, a round face, and no whiskers? Which nodes did you pass through?
2. What is the difference between a decision node and a leaf node?

## Links

- Next: [[02 - Learning Process]]
