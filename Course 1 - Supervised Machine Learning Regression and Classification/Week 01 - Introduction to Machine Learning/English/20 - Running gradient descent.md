# Running gradient descent

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 20 of 20 (5 min) — Arabic version: [[20 - Running gradient descent - عربي]]

## Gradient descent in action

Watch three views at once: the line on the data, the point on the contour plot, and the point on the 3D surface. For the demo, initialize $w = -0.1$, $b = 900$, so $f(x) = -0.1x + 900$ (often both start at 0; this start makes the journey visible).

Each gradient descent step moves $(w, b)$ a little down and to the right on the contour plot, the cost decreases at every update, and the line fits the data better and better, until it reaches the global minimum — a relatively good straight-line fit. Then predict: a 1,250 square foot house reads off at maybe $250,000.

The trajectory on the contour plot and the cost dropping each iteration:

![](../Charts/chart-gd-trajectory.png)

## Batch gradient descent

This version is called **batch gradient descent**: every step looks at **all** training examples, because the derivative sums over $i = 1$ to $m$, the whole batch. (The DeepLearning.AI newsletter "The Batch" is named after this concept.) Other versions of gradient descent look at smaller subsets each step; for linear regression here, we use batch.

## Week wrap-up

You can now implement linear regression with one variable — your first ML model. The optional lab reviews the code, plots cost vs iterations, and shows the contour trajectory. Practice quizzes are worth doing and can be retaken.

Next week: linear regression with many features instead of one, fitting non-linear curves, and practical tips for making it work well.

## Try it yourself

1. What makes gradient descent "batch" gradient descent?
2. In the demo, what happens to the line and to $J$ at every step?

## Links

- Previous: [[19 - Gradient descent for linear regression]]
