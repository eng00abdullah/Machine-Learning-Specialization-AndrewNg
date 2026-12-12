# Regularized linear regression

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 14 of 14 (9 min) — Arabic version: [[14 - Regularized linear regression - عربي]]

## Gradient descent with the new cost

The update rules look exactly the same as before. Only the derivative with respect to $w_j$ changes, gaining one extra term:

$$\frac{\partial}{\partial w_j} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j + \frac{\lambda}{m} w_j$$

$$\frac{\partial}{\partial b} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

The $b$ derivative is unchanged, because $b$ is not regularized. So gradient descent is:

$$w_j := w_j - \alpha \left[ \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j + \frac{\lambda}{m} w_j \right] \quad \text{for } j = 1, \dots, n$$

$$b := b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

Simultaneous updates, as always. Vectorized:

```python
err = X @ w + b - y
dj_dw = X.T @ err / m + (lam / m) * w   # extra regularization term
dj_db = np.sum(err) / m                 # b unchanged
w = w - alpha * dj_dw
b = b - alpha * dj_db
```

## Intuition: shrink a little every iteration (optional)

Rearrange the $w_j$ update:

$$w_j := w_j \left( 1 - \alpha \frac{\lambda}{m} \right) - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j$$

The second part is the usual unregularized update. The new part multiplies $w_j$ by $\left(1 - \alpha \frac{\lambda}{m}\right)$ first. With $\alpha = 0.01$, $\lambda = 1$, $m = 50$: $\alpha \lambda / m = 0.0002$, so the factor is $0.9998$, slightly less than 1. Every iteration shrinks $w_j$ a little bit before the usual update. That is exactly how regularization keeps parameters small.

Derivative check (optional): differentiating the regularization term $\frac{\lambda}{2m} \sum_j w_j^2$ with respect to $w_j$ gives $\frac{\lambda}{2m} \cdot 2 w_j = \frac{\lambda}{m} w_j$, the 2s cancel, same trick as the squared error term.

Regularized linear regression is how you avoid overfitting when you have a lot of features and a relatively small training set.

## Try it yourself

1. What is the only change to gradient descent when you add regularization, and which parameter is untouched?
2. With $\alpha = 0.01$, $\lambda = 10$, $m = 50$, by what factor is $w_j$ shrunk each iteration before the usual update?

## Links

- Previous: [[13 - Cost function with regularization]]
