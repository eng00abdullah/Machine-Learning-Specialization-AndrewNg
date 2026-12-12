# Feature scaling part 1

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 5 of 14 (10 min) — Arabic version: [[05 - Feature scaling part 1 - عربي]]

## Feature size versus parameter size

Predict house price with two features: $x_1$ = size, ranging 300 to 2,000 sq ft, and $x_2$ = number of bedrooms, ranging 0 to 5. Take a house with $x_1 = 2000$, $x_2 = 5$, price \$500k.

Try $w_1 = 50$, $w_2 = 0.1$, $b = 50$: prediction $= 50 \times 2000 + 0.1 \times 5 + 50$, over 100,000 thousand dollars. Way off.

Swap them, $w_1 = 0.1$, $w_2 = 50$, $b = 50$: prediction $= 0.1 \times 2000 + 50 \times 5 + 50 = 200 + 250 + 50 = 500$, exactly \$500k.

The pattern: **when a feature takes large values, a good parameter for it is small; when a feature takes small values, its parameter is large.** Because $w_1$ gets multiplied by a big number (size), even a tiny change in $w_1$ moves the prediction and the cost a lot. Changing $w_2$ needs a much bigger change to matter.

## What this does to gradient descent

On a contour plot of $J(w_1, w_2)$, $w_1$ only ranges about 0 to 1 while $w_2$ ranges about 10 to 100, so the contours are tall, skinny ellipses. Gradient descent on skinny contours bounces back and forth for a long time before finding the minimum.

**Feature scaling** fixes this: transform the data so every feature takes a comparable range, say both $x_1$ and $x_2$ between 0 and 1. The contours become round like circles, and gradient descent takes a much more direct path to the global minimum.

Unscaled skinny contours with a zigzag path, versus scaled round contours:

![](../Charts/chart-feature-scaling-contours.png)

Recap: features with very different ranges make gradient descent run slowly. Rescaling them to comparable ranges speeds it up significantly. How to actually do the rescaling is the next video.

## Try it yourself

1. A feature ranges 0 to 100,000 and another ranges 0 to 1. Which one will probably get the smaller parameter, and why?
2. Why do tall skinny contours make gradient descent bounce instead of going straight?

## Links

- Previous: [[04 - Gradient descent for multiple linear regression]]
- Next: [[06 - Feature scaling part 2]]
