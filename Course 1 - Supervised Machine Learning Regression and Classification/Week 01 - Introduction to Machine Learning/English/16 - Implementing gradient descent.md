# Implementing gradient descent

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 16 of 20 (9 min) — Arabic version: [[16 - Implementing gradient descent - عربي]]

## The update rules

Repeat until convergence:

$$w := w - \alpha \frac{d}{dw} J(w,b)$$

$$b := b - \alpha \frac{d}{db} J(w,b)$$

- $:=$ is **assignment**: store the right-hand side in the variable, like `a = a + 1` in code. It is not a math truth claim ($a = a + 1$ can never be true; code writes equality tests as `==`).
- $\alpha$ (alpha) is the **learning rate**: a small positive number, often around 0.01. It controls how big a step you take downhill. Large $\alpha$ = aggressive huge steps; small $\alpha$ = tiny baby steps.
- The derivative term $\frac{d}{dw} J(w,b)$ tells you the direction of the step, and together with $\alpha$ its size. (Derivatives are calculus, but you do not need calculus to use this — next video builds the intuition.)

**Convergence** means you have reached a local minimum where $w$ and $b$ barely change with each additional step.

## Simultaneous update — the subtle detail

Update $w$ and $b$ **at the same time**, using the old values on both right-hand sides:

```python
temp_w = w - alpha * dj_dw
temp_b = b - alpha * dj_db
w, b = temp_w, temp_b
```

The incorrect version updates $w$ first, then computes the $b$ update using the new $w$ inside the derivative — that is a different algorithm with different properties. It would probably still work more or less, but when people say gradient descent they always mean the simultaneous update. In code, the correct way is also the natural way.

## Try it yourself

1. In $w := w - \alpha \frac{d}{dw}J(w,b)$, what does each symbol do?
2. What goes wrong if you update $w$ before computing the update for $b$?

## Links

- Previous: [[15 - Gradient descent]]
- Next: [[17 - Gradient descent intuition]]
