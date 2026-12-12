# Visualization examples

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 14 of 20 (6 min) — Arabic version: [[14 - Visualization examples - عربي]]

## Reading (w, b) choices off the contour plot

Each point on the $J$ contour plot is a pair $(w, b)$, which is a line on the data plot. Examples from the video:

- $w \approx -0.15$, $b \approx 800$: line crosses the vertical axis at 800 with a negative slope. Terrible fit, point far from the minimum, high cost.
- $w = 0$, $b \approx 360$: flat line $f(x) = 360$. Still not great, but closer.
- Another choice further from the minimum than the previous one — worse fit again.
- A choice very close to the center of the smallest ellipse: the line fits the data well, and the sum of squared errors is close to the minimum possible over all straight lines.

Example $(w, b)$ choices on the contour plot — closer to the center means a better line:

![](../Charts/chart-contour-examples.png)

## Why we need an algorithm

Reading the best $(w, b)$ off a contour plot by eye is not a real procedure, and it will not work for complex models with many parameters. What you want is an efficient algorithm, written in code, that automatically finds the parameters minimizing $J$.

That algorithm is **gradient descent** — one of the most important algorithms in machine learning, used to train everything from linear regression to the biggest AI models. The optional lab lets you click on the contour plot and see the corresponding line, plus rotate the 3D surface.

## Try it yourself

1. A point on the contour plot is far from the center. What does the corresponding line look like on the data?
2. Why is eyeballing the contour plot not a practical way to fit models?

## Links

- Previous: [[13 - Visualizing the cost function]]
- Next: [[15 - Gradient descent]]
