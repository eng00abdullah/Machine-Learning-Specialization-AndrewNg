# Using one-hot encoding of categorical features

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 6 of 14 (8 min) — Arabic version: [[06 - Using one-hot encoding of categorical features - عربي]]

## Features with more than two values

So far every feature had two possible values. Suppose ear shape can now be pointy, floppy, or oval — three values. Splitting on it directly would create three sub-branches. Instead, use **one-hot encoding**: replace the one feature with three new binary features:

- Has pointy ears? (0/1)
- Has floppy ears? (0/1)
- Has oval ears? (0/1)

An animal with pointy ears becomes $(1, 0, 0)$; oval ears becomes $(0, 0, 1)$. The table below shows the encoding for a few examples.

![](../Charts/chart-one-hot.png)

## The general rule

If a categorical feature takes $k$ possible values, replace it with $k$ binary features, each 0 or 1. In every row exactly one of them is 1 — the "hot" feature — which is where the name comes from. Now every feature is binary again, and the decision tree algorithm from the previous videos applies with no changes.

## It also works for neural networks

One-hot encoding is not just for trees. Encode face shape as round = 1, not round = 0, whiskers as present = 1, absent = 0, and ear shape as its three one-hot features: that gives a list of 5 numbers you can feed to a neural network or logistic regression, which expect numeric inputs. Any time you need to turn categorical features into numbers, one-hot encoding is the standard trick.

## Try it yourself

1. A feature "color" takes 4 values: red, green, blue, black. How many one-hot features does it become, and what is the encoding of a blue example?
2. Why does one-hot encoding let the existing decision tree algorithm handle multi-valued features without modification?

## Links

- Previous: [[05 - Putting it together]]
- Next: [[07 - Continuous valued features]]
