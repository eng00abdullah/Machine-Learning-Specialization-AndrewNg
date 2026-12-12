# Continuous valued features

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 7 of 14 (9 min) — Arabic version: [[07 - Continuous valued features - عربي]]

## Adding a numeric feature: weight

Add a new feature to the cat dataset: the animal's weight in pounds. Cats tend to be lighter than dogs, so weight is useful — but it is continuous, it can be any number. How does a tree split on it?

The split takes the form "weight $\le$ threshold?" for some threshold the algorithm chooses. The job is to try many candidate thresholds and pick the one with the highest information gain.

## Trying thresholds

Plot weight on the horizontal axis and the label (cat on top, not cat below). Then test thresholds:

- Weight $\le 8$: left has 2 cats, right has 3 cats and 5 dogs. Information gain $= H(0.5) - [\frac{2}{10} H(2/2) + \frac{8}{10} H(3/8)] = 0.24$.
- Weight $\le 9$: left has 4 examples, all cats; right has 6 examples with 1 cat. Information gain $= H(0.5) - [\frac{4}{10} H(4/4) + \frac{6}{10} H(1/6)] = 0.61$. Much better.
- Weight $\le 13$: information gain $= 0.40$.

The chart below shows the data and these three candidate thresholds with their gains.

![](../Charts/chart-weight-threshold.png)

## Which thresholds to try?

Sort the examples by the feature value and take the midpoints between consecutive sorted values as candidate thresholds. With 10 training examples that gives 9 thresholds to test. Compute information gain for each, keep the best, and compare it against the best split on every other feature. Here 0.61 beats ear shape's 0.28, so the root would split on weight $\le 9$, and the algorithm then recurses on the two subsets as usual.

## Summary

For a continuous feature, at every node: try different thresholds, run the usual information gain calculation for each, and split on the continuous feature with its best threshold if that beats all other features. That is the whole modification.

## Try it yourself

1. With 20 training examples, how many candidate thresholds do you test for one continuous feature, and where do they come from?
2. Why does weight $\le 9$ (gain 0.61) beat ear shape (gain 0.28) for the root split?

## Links

- Previous: [[06 - Using one-hot encoding of categorical features]]
- Next: [[08 - Regression Trees]]
