# Gradient descent for linear regression

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 19 of 20 (6 min) — Arabic version: [[19 - Gradient descent for linear regression - عربي]]

## Putting it together

Linear regression model $f(x) = wx + b$, squared error cost, gradient descent. The derivative terms work out to:

$$\frac{d}{dw} J(w,b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x^{(i)}$$

$$\frac{d}{db} J(w,b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)$$

Same shape; the $w$ derivative has the extra $x^{(i)}$ factor. Plug them into the update rules and repeat until convergence, updating $w$ and $b$ simultaneously:

$$w := w - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x^{(i)}$$

$$b := b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)$$

## Where the formulas come from (optional)

Calculus: differentiate $J$; the 2 from the square cancels the 2 in $\frac{1}{2m}$ — that is exactly why the cost was defined with $\frac{1}{2m}$, to make the derivative neat. You can skip the derivation entirely and still implement everything.

## Convex: one global minimum

The hilly-park surface with multiple valleys is **not** what linear regression gives you. The squared error cost is always a bowl — technically a **convex** function — with a single **global minimum** and no other local minima. So with a reasonable learning rate, gradient descent on linear regression always converges to the global minimum, wherever you start.

## Code

```python
def gradient_descent(x, y, w, b, alpha, iterations):
    m = len(x)
    for _ in range(iterations):
        err = w * x + b - y
        dj_dw = np.sum(err * x) / m
        dj_db = np.sum(err) / m
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b   # simultaneous update
    return w, b
```

## Try it yourself

1. What is the only difference between the two derivative formulas?
2. Why does linear regression not suffer from local minima?

## Links

- Previous: [[18 - Learning rate]]
- Next: [[20 - Running gradient descent]]
