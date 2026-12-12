# Choosing a split Information Gain

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 4 of 14 (10 min) — Arabic version: [[04 - Choosing a split Information Gain - عربي]]

## The idea: pick the split that reduces entropy most

At a node, try every feature and choose the one whose split reduces impurity the most. The reduction in entropy is called **information gain**.

## The three candidate splits at the root

The root has 5 cats and 5 dogs, so $p_1^{root} = 0.5$ and $H(0.5) = 1$, maximum impurity.

**Ear shape:** left 4/5 cats ($p_1 = 0.8$, $H \approx 0.72$), right 1/5 cats ($p_1 = 0.2$, $H \approx 0.72$).

**Face shape:** left 4/7 cats ($H \approx 0.99$), right 1/3 cats ($H \approx 0.92$).

**Whiskers:** left 3/4 cats, right 2/6 cats.

Each split gives two entropy numbers. To compare splits with one number, take a **weighted average** of the left and right entropies, weighted by the fraction of examples that went each way. A big impure subset is worse than a small impure one, so subsets with more examples count more.

## Information gain

By convention we compute the reduction compared with not splitting at all:

$$\text{Information gain} = H(p_1^{root}) - \left[ w^{left} H(p_1^{left}) + w^{right} H(p_1^{right}) \right]$$

where $w^{left}$ and $w^{right}$ are the fractions of examples going left and right, and $p_1^{left}$, $p_1^{right}$ are the fractions of cats in each subset.

For the three features:

- Ear shape: $1 - [\frac{5}{10} H(0.8) + \frac{5}{10} H(0.2)] = 0.28$
- Face shape: $1 - [\frac{7}{10} H(4/7) + \frac{3}{10} H(1/3)] = 0.03$
- Whiskers: $1 - [\frac{4}{10} H(0.75) + \frac{6}{10} H(1/3)] = 0.12$

The chart below compares the three information gains side by side.

![](../Charts/chart-info-gain.png)

Ear shape wins with 0.28, so the root splits on ear shape.

## Why measure the reduction?

Partly convention, but it is also useful: one stopping criterion is to stop splitting when the information gain is below a threshold — if a split barely reduces entropy, it just makes the tree bigger and risks overfitting.

## Try it yourself

1. A split sends 8 of 10 examples left with entropy 0.5, and 2 right with entropy 0. The root entropy is 1. What is the information gain?
2. Why is the weighted average used instead of a plain average of the two entropies?

## Links

- Previous: [[03 - Measuring purity]]
- Next: [[05 - Putting it together]]
