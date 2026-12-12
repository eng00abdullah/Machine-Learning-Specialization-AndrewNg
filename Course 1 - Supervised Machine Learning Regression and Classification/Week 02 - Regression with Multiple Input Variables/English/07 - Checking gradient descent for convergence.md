# Checking gradient descent for convergence

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 7 of 14 (6 min) — Arabic version: [[07 - Checking gradient descent for convergence - عربي]]

## Plot the learning curve

How do you know gradient descent is actually converging to the global minimum? Plot the **learning curve**: cost $J$ on the vertical axis, **number of iterations** on the horizontal axis. Each point is $J$ computed with the parameters after that many simultaneous updates. So the point at 100 iterations is the cost of the $\vec{w}, b$ you have after 100 updates; the point at 200 is after 200 updates.

Note this is a different graph from before: the horizontal axis is iterations, not a parameter like $w$.

A healthy learning curve decreases, then flattens out when converged:

![](../Charts/chart-learning-curve.png)

## Reading the curve

- If gradient descent is implemented correctly, $J$ should **decrease after every single iteration**. If $J$ ever increases, either $\alpha$ is poorly chosen (usually too large) or there is a bug in the code.
- When the curve levels off, say by 300 iterations and flat by 400, gradient descent has more or less converged: more iterations will not reduce $J$ much.
- How many iterations convergence takes varies a lot: 30 in one application, 1,000 or 100,000 in another. You cannot know in advance, which is why you plot the curve.

## Automatic convergence test

Let $\epsilon$ be a small number, e.g. $\epsilon = 0.001 = 10^{-3}$. If $J$ decreases by less than $\epsilon$ in one iteration, declare convergence. In practice choosing a good $\epsilon$ threshold is difficult, so looking at the graph is usually more reliable, and it also warns you early if something is wrong.

## Try it yourself

1. Your learning curve goes down, then jumps up at iteration 50. What are the two likely causes?
2. Why is the automatic convergence test with $\epsilon$ hard to rely on?

## Links

- Previous: [[06 - Feature scaling part 2]]
- Next: [[08 - Choosing the learning rate]]
