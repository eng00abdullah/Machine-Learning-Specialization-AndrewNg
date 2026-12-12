# Random forest algorithm

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 11 of 14 (10 min) — Arabic version: [[11 - Random forest algorithm - عربي]]

## Bagged decision trees

Given a training set of size $m$, repeat $B$ times:

1. Use sampling with replacement to create a new training set of size $m$.
2. Train a decision tree on it.

Then predict by majority vote over the $B$ trees. This is called a **bagged decision tree** ensemble — "bag" for the virtual bag you sample from, which is also where the letter $B$ comes from.

The diagram below shows the bagging procedure.

![](../Charts/chart-random-forest.png)

Typical $B$ is around 100 (people use values like 64 or 128). Larger $B$ never hurts performance, but past roughly 100 the gains flatten out — diminishing returns — so there is no point training 1000 trees and slowing everything down.

## The random forest modification

Even with resampling, many trees may still pick the same feature at the root and near the root, making the trees too similar. The **random forest** adds one randomization: at each node, instead of considering all $n$ features for the split, pick a random subset of $k < n$ features and choose the best split only among those. When $n$ is large (dozens to hundreds), a typical choice is $k = \sqrt{n}$.

More different trees means the vote is more accurate and the algorithm more robust than a single tree.

## Why it is robust

Sampling with replacement makes the algorithm explore many small changes to the data and average over them. So any one small change to the training set is unlikely to swing the overall output — the opposite of the single-tree sensitivity from two videos ago.

(And the joke from the video: where does a machine learning engineer go camping? In a random forest.)

## Try it yourself

1. Your training set has $m = 500$ examples and you build $B = 100$ trees. How big is each resampled training set, and roughly how many trees is it worth building?
2. With $n = 100$ features, what is a typical $k$ for the random feature subset at each node, and why restrict the choice at all?

## Links

- Previous: [[10 - Sampling with replacement]]
- Next: [[12 - XGBoost]]
