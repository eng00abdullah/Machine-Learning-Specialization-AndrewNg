# Gradient descent for multiple linear regression

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 4 of 14 (7 min) — Arabic version: [[04 - Gradient descent for multiple linear regression - عربي]]

## Putting it together

Model and cost in vector notation:

$$f_{\vec{w},b}(\vec{x}) = \vec{w} \cdot \vec{x} + b, \qquad J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2$$

Gradient descent updates every parameter, simultaneously, until convergence:

$$w_j := w_j - \alpha \frac{\partial}{\partial w_j} J(\vec{w}, b) \quad \text{for } j = 1, \dots, n$$

$$b := b - \alpha \frac{\partial}{\partial b} J(\vec{w}, b)$$

The derivative terms look almost the same as the one-feature case. The only change: $x^{(i)}$ becomes $x^{(i)}_j$, the $j$-th feature of example $i$:

$$\frac{\partial}{\partial w_j} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j$$

$$\frac{\partial}{\partial b} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

## Vectorized code

With $\vec{w}$ and the derivatives as NumPy arrays, one gradient descent step is:

```python
err = X @ w + b - y            # predictions minus targets, all m examples
dj_dw = X.T @ err / m          # derivative for every w_j at once
dj_db = np.sum(err) / m
w = w - alpha * dj_dw          # simultaneous update
b = b - alpha * dj_db
```

Here `X` is the matrix whose rows are the training examples $\vec{x}^{(i)}$.

## Side note: the normal equation

There is an alternative that solves for $\vec{w}$ and $b$ in one go using linear algebra, called the **normal equation**. You do not need its details. Just know:

- It works only for linear regression, not for logistic regression, neural networks, etc.
- It gets slow when the number of features $n$ is large.
- Almost no practitioner implements it themselves, but a mature library's linear regression may use it behind the scenes. If an interviewer mentions "normal equation", this is what they mean.

For implementing things yourself, gradient descent is the better tool, and it generalizes to everything else in this specialization. Multiple linear regression is probably the single most widely used learning algorithm in the world today.

## Try it yourself

1. What is the only difference between the derivative formula here and the one-feature version from Week 01?
2. Why is gradient descent preferred over the normal equation for your own implementations?

## Links

- Previous: [[03 - Vectorization part 2]]
- Next: [[05 - Feature scaling part 1]]
