# Cost function formula

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 11 of 20 (9 min) — Arabic version: [[11 - Cost function formula - عربي]]

## Parameters w and b

$w$ and $b$ are the **parameters** of the model — the variables you adjust during training to improve it. They are also called coefficients or weights. Different $(w, b)$ give different lines:

- $w = 0$, $b = 1.5$: $f(x) = 1.5$, a horizontal line. It always predicts 1.5. Here $b$ is the **y-intercept**, where the line crosses the vertical axis.
- $w = 0.5$, $b = 0$: $f(x) = 0.5x$. At $x = 2$, prediction is 1. The slope is 0.5 — $w$ is the slope.
- $w = 0.5$, $b = 1$: $f(x) = 0.5x + 1$. Crosses the vertical axis at $b = 1$; at $x = 2$ the prediction is 2. Slope still 0.5.

So: **$w$ = slope, $b$ = y-intercept.** The goal is to choose $w$ and $b$ so the line passes close to the training points.

## Building the cost function

For training example $i$, the prediction is $\hat{y}^{(i)} = f(x^{(i)}) = wx^{(i)} + b$, and the **error** is $\hat{y}^{(i)} - y^{(i)}$. Square it, sum over all $m$ examples, and average. By convention we divide by $2m$ instead of $m$ — the extra 2 just makes later calculus neater; the cost works either way.

$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)^2$$

This is the **squared error cost function**, by far the most commonly used cost for linear regression and for regression problems in general. Dividing by $m$ means the cost does not automatically grow just because the training set is bigger.

The plan: find $w$ and $b$ that make $J(w,b)$ as small as possible. Small $J$ = predictions close to targets = line fits well.

## Code

```python
import numpy as np

def compute_cost(w, b, x, y):
    m = len(x)
    return np.sum((w * x + b - y) ** 2) / (2 * m)
```

## Try it yourself

1. For $f(x) = 0.5x + 1$, what is the prediction at $x = 4$? What are the slope and intercept?
2. Why divide by $m$ in the cost function? Why the extra 2?

## Links

- Previous: [[10 - Linear regression model part 2]]
- Next: [[12 - Cost function intuition]]
