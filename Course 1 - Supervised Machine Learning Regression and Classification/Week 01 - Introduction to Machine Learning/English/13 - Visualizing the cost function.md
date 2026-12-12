# Visualizing the cost function

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 13 of 20 (8 min) — Arabic version: [[13 - Visualizing the cost function - عربي]]

## Two parameters: the bowl

Back to the full model $f(x) = wx + b$ on the housing data. A bad choice first: $w = 0.06$, $b = 50$ consistently underestimates prices.

With one parameter, $J(w)$ was a U-shaped curve. With two parameters, $J(w,b)$ is the same idea in 3D: a bowl (soup bowl, dinner plate, hammock — pick your favorite). Every point on the surface is one choice of $(w, b)$; its height is the cost $J(w,b)$.

The 3D surface of $J(w,b)$ for housing-style data:

![](../Charts/chart-cost-surface.png)

## Contour plots

A **contour plot** draws the same function in 2D, like a topographic map of a mountain (Ng uses Mount Fuji). Slice the bowl horizontally at different heights; each slice is an ellipse (oval) of points that all have exactly the same cost. Axes: $w$ horizontal, $b$ vertical. The minimum is at the center of the smallest ellipse.

Same cost function as a contour plot — ellipses of equal cost, minimum in the center:

![](../Charts/chart-cost-contour.png)

Three different points on the same ellipse have different $(w, b)$ but identical $J$ — and in the video's example all three are bad fits, because that ellipse is far from the center.

Imagine looking straight down at the bowl from an airplane: the ovals are at the same height, and the bottom of the bowl is in the middle of the smallest oval.

## Try it yourself

1. What does one ellipse in a contour plot represent?
2. Where is the minimum of $J(w,b)$ on the contour plot, and what does it correspond to on the data plot?

## Links

- Previous: [[12 - Cost function intuition]]
- Next: [[14 - Visualization examples]]
