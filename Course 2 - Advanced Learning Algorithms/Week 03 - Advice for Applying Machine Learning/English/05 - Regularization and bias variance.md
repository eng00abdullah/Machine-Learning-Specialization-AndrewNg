# 05 - Regularization and bias variance

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 5 of 17 (9 min) — Arabic version: [[05 - Regularization and bias variance - عربي]]

## The two extremes of lambda

Take a 4th-order polynomial fit with regularization. $\lambda$ controls the trade-off between keeping the parameters $\vec{w}$ small and fitting the training data well.

- Very large $\lambda$, say $\lambda=10{,}000$: the algorithm is strongly pushed to keep $w_1,w_2,\dots$ near zero, so $f(x)\approx b$, roughly a constant. High bias, underfitting, $J_{train}$ large.
- $\lambda=0$: no regularization at all, the wiggly 4th-order curve that overfits. $J_{train}$ small but $J_{cv}$ large, $J_{cv}\gg J_{train}$. High variance.
- Intermediate $\lambda$: hopefully just right, with small $J_{train}$ and small $J_{cv}$.

## Choosing lambda with cross-validation

Same procedure as choosing the degree $d$. Try a range of values, fit on the training set for each, and compare $J_{cv}$:

$$\lambda = 0,\; 0.01,\; 0.02,\; 0.04,\; \dots \text{ (doubling)} \dots,\; \approx 10$$

That gives parameters $\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}$ up to $\vec{w}^{\langle 12\rangle},b^{\langle 12\rangle}$ and their cross-validation errors $J_{cv}(\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}),\dots,J_{cv}(\vec{w}^{\langle 12\rangle},b^{\langle 12\rangle})$. Pick the $\lambda$ with the lowest $J_{cv}$, say $\vec{w}^{\langle 5\rangle},b^{\langle 5\rangle}$, use those parameters, and report $J_{test}(\vec{w}^{\langle 5\rangle},b^{\langle 5\rangle})$ as the generalization error estimate.

## How the errors move with lambda

Plot against $\lambda$. On the left ($\lambda$ near 0) the model overfits: $J_{train}$ small, $J_{cv}$ large. On the right ($\lambda=10{,}000$) it underfits: both errors high. As $\lambda$ grows, more weight goes to keeping $\vec{w}$ small and less to fitting the training set, so $J_{train}$ tends to increase. $J_{cv}$ is U-shaped, high at both extremes and lowest for some intermediate $\lambda$. Cross-validation samples many $\lambda$ values and picks one near that bottom.

The chart below shows $J_{train}$ rising with $\lambda$ while $J_{cv}$ dips at an intermediate value.

![](../Charts/chart-regularization-lambda.png)

Compare with the previous video's plot against degree $d$: the two look like mirror images. With degree, underfitting was on the left and overfitting on the right; with $\lambda$, high variance is on the left and high bias on the right. Either way, cross-validation picks a good value.

Next question: what do "high" and "much higher" actually mean for $J_{train}$ and $J_{cv}$? That needs a baseline level of performance, next video.

## Try it yourself

1. With $\lambda=10{,}000$ on a 4th-order polynomial, roughly what does $f(x)$ look like, and is that high bias or high variance?
2. You try $\lambda=0, 0.01, 0.02, 0.04, \dots$ doubling up to about 10. Which set do you use to pick $\lambda$, and which set do you use to report the final error?

## Links

- Previous: [[04 - Diagnosing bias and variance]]
- Next: [[06 - Establishing a baseline level of performance]]
