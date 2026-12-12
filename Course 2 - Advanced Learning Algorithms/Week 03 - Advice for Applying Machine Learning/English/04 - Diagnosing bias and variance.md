# 04 - Diagnosing bias and variance

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 4 of 17 (8 min) — Arabic version: [[04 - Diagnosing bias and variance - عربي]]

## Reading bias and variance off two numbers

A model almost never works well the first time. The question is what to try next, and bias/variance is one of the most useful diagnostics for that. With one feature you can see it in a plot: a straight line ($d=1$) underfits, high bias; a 4th-order polynomial ($d=4$) overfits, high variance; a quadratic ($d=2$) looks just right. With many features you cannot plot $f$, so use $J_{train}$ and $J_{cv}$ instead.

- High bias (underfitting, $d=1$): $J_{train}$ is high, it is not even doing well on the training set. $J_{cv}$ is also high, and usually close to $J_{train}$.
- High variance (overfitting, $d=4$): $J_{train}$ is low, but $J_{cv}$ is much higher than $J_{train}$, written $J_{cv} \gg J_{train}$. It does much better on data it has seen than on data it has not.
- Just right ($d=2$): $J_{train}$ is low and $J_{cv}$ is also low, not much worse than $J_{train}$. Neither problem.

So the two signatures to remember: $J_{train}$ high means high bias; $J_{cv} \gg J_{train}$ means high variance.

## How the errors move with degree

Plot the errors against polynomial degree $d$ (no regularization). As $d$ increases, the model fits the training data better and better, so $J_{train}$ keeps going down. But $J_{cv}$ is U-shaped: high at $d=1$ (underfitting), low in the middle ($d=2$ here), high again at $d=4$ and beyond (overfitting). Only the middle is just right, which is why the quadratic wins on cross-validation error.

The chart below shows $J_{train}$ falling with degree while $J_{cv}$ dips in the middle and rises again.

![](../Charts/chart-bias-variance.png)

## Both at once

Sometimes a model has high bias and high variance at the same time. Rare for simple linear regression, but it happens with neural networks. The signature is $J_{train}$ high and $J_{cv}$ even much higher than $J_{train}$. Picture a model that overfits part of the input space and does not even fit the training data in another part. Most applications have mainly one of the two problems, but both together is possible.

Whenever you train a model, check how much of the problem is bias and how much is variance. That tells you what kind of fix to try next.

## Try it yourself

1. Model A: $J_{train}$ high, $J_{cv}$ high and close to it. Model B: $J_{train}$ low, $J_{cv}$ much higher. Which is high bias and which is high variance?
2. As polynomial degree increases with no regularization, what happens to $J_{train}$, and why does $J_{cv}$ go down then up?

## Links

- Previous: [[03 - Model selection and training cross validation test sets]]
- Next: [[05 - Regularization and bias variance]]
