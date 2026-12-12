# Cost function intuition

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 12 of 20 (15 min) — Arabic version: [[12 - Cost function intuition - عربي]]

## Simplify: one parameter

To visualize what $J$ does, temporarily set $b = 0$. The model becomes $f_w(x) = wx$ — a line through the origin — and the cost is a function of $w$ alone: $J(w)$. Goal: find the $w$ that minimizes $J(w)$.

Key distinction: $f$ is a function of $x$ (with $w$ fixed); $J$ is a function of the parameter $w$.

## Worked example: (1,1), (2,2), (3,3)

Training set of three points, $m = 3$.

- **$w = 1$**: line $f(x) = x$ passes through all three points. Every error is 0, so $J(1) = 0$.
- **$w = 0.5$**: predictions 0.5, 1, 1.5 against targets 1, 2, 3. Squared errors: $(0.5-1)^2 + (1-2)^2 + (1.5-3)^2 = 0.25 + 1 + 2.25 = 3.5$. Then $J(0.5) = \frac{3.5}{2 \cdot 3} \approx 0.58$. Visually each error is the vertical gap between the point and the line.
- **$w = 0$**: flat line on the x-axis. $J(0) = \frac{1}{6}(1^2 + 2^2 + 3^2) = \frac{14}{6} \approx 2.33$.
- **$w = -0.5$**: downward line, even worse: $J(-0.5) \approx 5.25$.

Plotting $J$ for many values of $w$ traces out a U-shaped curve (a parabola) with its minimum at $w = 1$:

![](../Charts/chart-cost-parabola.png)

## The takeaway

Each value of $w$ is a different line on the left plot and a single point on the $J(w)$ plot on the right. Choosing $w$ to minimize $J$ picks the line that fits best — here $w = 1$, $J = 0$. In the full model you do the same over both $w$ and $b$: minimize $J(w,b)$.

## Try it yourself

1. For the same three points, compute $J(2)$ by hand. Is it bigger or smaller than $J(0)$?
2. Why is the horizontal axis of the cost plot labeled $w$ and not $x$?

## Links

- Previous: [[11 - Cost function formula]]
- Next: [[13 - Visualizing the cost function]]
