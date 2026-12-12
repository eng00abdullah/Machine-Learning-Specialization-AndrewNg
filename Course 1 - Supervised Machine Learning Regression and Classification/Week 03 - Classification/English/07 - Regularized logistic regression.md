# Regularized logistic regression

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 7 of 8 (6 min) — Arabic version: [[07 - Regularized logistic regression - عربي]]

## The overfitting risk

With high-order polynomial features pushed through the sigmoid, logistic regression can draw an overly complex decision boundary that overfits the training set. The same risk appears whenever you train with a lot of features, polynomial or otherwise.

## Add the regularization term

Take the logistic cost and add the same penalty used for regularized linear regression:

$$J(\vec{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(f(\vec{x}^{(i)})\right) + \left(1 - y^{(i)}\right) \log\left(1 - f(\vec{x}^{(i)})\right) \right] + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

Minimizing this penalizes large $w_1, \dots, w_n$ and keeps them from growing too big. Even with a high-order polynomial and many parameters, the resulting boundary stays reasonable and generalizes better to new examples.

This chart fits degree-5 polynomial logistic regression to the same data with and without regularization — unregularized, the boundary wraps around individual points; regularized, it stays smooth:

![](../Charts/chart-regularized-boundary.png)

## Gradient descent with regularization

Only one thing changes: the derivative with respect to $w_j$ gains an extra term:

$$\frac{\partial}{\partial w_j} J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)} + \frac{\lambda}{m} w_j$$

The $b$ update is unchanged — as with linear regression, we regularize the $w_j$ parameters but not $b$. And again the equations look identical to regularized linear regression; the only difference is that $f$ is now the sigmoid applied to $z$ instead of the linear function.

In `week03_code.py` you can see the shrinkage directly: as $\lambda$ goes $0 \to 1 \to 10 \to 100$, the weight norm $|w|$ drops $6.85 \to 3.20 \to 1.46 \to 0.40$, with training accuracy easing from 96% to 94%.

## Closing thought from Ng

Linear regression plus logistic regression, understood and applied well, is already enough to build very valuable applications — plenty of engineers in Silicon Valley create a lot of value with exactly this. Knowing when and how to reduce overfitting is one of the most valuable real-world skills. Next course: neural networks, which reuse cost functions, gradient descent, and sigmoid functions from this course.

## Try it yourself

1. In the regularized cost, what happens to the boundary if $\lambda$ is enormous? If $\lambda = 0$?
2. Why is $b$ not regularized?

## Links

- Previous: [[06 - Gradient Descent Implementation]]
- Next: [[08 - Andrew Ng and Fei-Fei Li on Human-Centered AI]]
