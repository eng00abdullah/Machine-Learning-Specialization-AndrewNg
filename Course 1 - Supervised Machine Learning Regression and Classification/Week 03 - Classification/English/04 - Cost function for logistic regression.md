# Cost function for logistic regression

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 4 of 8 (11 min) — Arabic version: [[04 - Cost function for logistic regression - عربي]]

## Squared error does not work here

The cost function measures how well parameters $\vec{w}, b$ fit the training set ($m$ examples, $n$ features, $y \in \{0,1\}$), so you can choose better parameters. For linear regression the squared error cost is **convex** — a bowl with one global minimum, and gradient descent reliably slides down to it.

Plug the sigmoid into that same squared error cost and the surface becomes **non-convex**: wiggly, with lots of local minima gradient descent can get stuck in. So squared error is a bad choice for logistic regression. We need a different cost that is convex again.

This schematic contrasts the two shapes:

![](../Charts/chart-convex-cost.png)

## Loss on one example, cost on the whole set

Write the cost as an average of per-example **losses**: $J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} L\left(f(\vec{x}^{(i)}), y^{(i)}\right)$. For linear regression the loss was $\frac{1}{2}(f(\vec{x}) - y)^2$. For logistic regression, define the loss in two cases:

$$L(f(\vec{x}), y) = \begin{cases} -\log(f(\vec{x})) & \text{if } y = 1 \\ -\log(1 - f(\vec{x})) & \text{if } y = 0 \end{cases}$$

## Why this loss makes sense

Case $y = 1$ (malignant tumor): loss is $-\log(f)$. Since $f$ is always in $[0, 1]$, only that part of the curve matters. Predict close to 1 and the loss is near 0 — you nearly got it right. Predict 0.5 and the loss is moderate ($-\log 0.5 \approx 0.69$). Predict 0.1 — only 10% chance, but the tumor really is malignant — and the loss jumps to about 2.30. As $f \to 0$ the loss shoots to infinity: the algorithm is strongly pushed never to predict near 0 when the truth is 1.

Case $y = 0$: loss is $-\log(1 - f)$, the mirror image. Predict near 0, loss near 0. Predict 0.999 — "99.9% certain malignant" when it is actually benign — and the loss explodes toward infinity.

Both cases in one picture:

![](../Charts/chart-logistic-loss.png)

In both cases: the further the prediction from the true label, the higher the loss, growing without bound for confident wrong predictions.

## The payoff: convex cost

With this loss, the overall cost $J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} L\left(f(\vec{x}^{(i)}), y^{(i)}\right)$ is convex — a smooth bowl — so gradient descent can be trusted to reach the global minimum. (Proving convexity is beyond the scope of the course.) Find the $\vec{w}, b$ minimizing $J$ and you have good parameters for logistic regression.

## Try it yourself

1. True label $y = 1$, model predicts $f(\vec{x}) = 0.9$. What is the loss? And if it predicts $0.01$?
2. Why is squared error fine for linear regression but a problem once the sigmoid is inside it?

## Links

- Previous: [[03 - Decision boundary]]
- Next: [[05 - Simplified Cost Function for Logistic Regression]]
