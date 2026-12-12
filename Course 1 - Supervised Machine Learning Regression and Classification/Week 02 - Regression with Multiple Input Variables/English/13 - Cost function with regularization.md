# Cost function with regularization

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 13 of 14 (6 min) — Arabic version: [[13 - Cost function with regularization - عربي]]

## Penalizing large parameters

Idea first: take the overfit 4th-order polynomial and add a penalty to the cost, like $+ 1000 \, w_3^2 + 1000 \, w_4^2$. The only way to keep this modified cost small is to make $w_3$ and $w_4$ close to 0, which nearly cancels the $x^3$ and $x^4$ features and brings the fit back close to the good quadratic.

General version: you usually do not know in advance which of your, say, 100 features matter, so penalize **all** the $w_j$ a bit. The regularized cost function:

$$J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

- First term: the usual squared error cost. Minimizing it fits the training data.
- Second term: the **regularization term**. Minimizing it keeps parameters small, which means a simpler, smoother, less wiggly model, less prone to overfitting.
- $\lambda$ (lambda) is the **regularization parameter**. It controls the trade-off between the two goals, like $\alpha$ controls step size.
- The $\frac{\lambda}{2m}$ scaling (same $2m$ as the first term) makes a good $\lambda$ more likely to keep working if the training set size $m$ grows.
- By convention $b$ is not penalized. It makes very little difference either way.

## Choosing lambda: the two extremes

- $\lambda = 0$: no regularization at all. Overly wiggly curve, overfits.
- $\lambda$ enormous, say $\lambda = 10^{10}$: the only way to minimize is $w_1, w_2, w_3, w_4 \approx 0$, so $f(x) \approx b$, a horizontal straight line. Underfits.
- $\lambda$ in between, just right: keep all the features, get a smooth curve that fits well.

The same 4th-order polynomial at the two extremes and in the middle:

![](../Charts/chart-regularization-lambda.png)

Later, with model selection, you will see systematic ways to choose $\lambda$.

## Try it yourself

1. In the regularized cost, what does each of the two terms push the algorithm to do?
2. What happens as $\lambda \to 0$ and as $\lambda$ becomes enormous?

## Links

- Previous: [[12 - Addressing overfitting]]
- Next: [[14 - Regularized linear regression]]
