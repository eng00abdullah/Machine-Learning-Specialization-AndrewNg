# Choosing the learning rate

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 8 of 14 (7 min) — Arabic version: [[08 - Choosing the learning rate - عربي]]

## Reading bad learning curves

- **$J$ sometimes goes up, sometimes down:** clear sign gradient descent is not working. Usually $\alpha$ is too large, so each step overshoots the minimum and lands higher on the other side. Fix: smaller $\alpha$.
- **$J$ consistently increases every iteration:** also usually $\alpha$ too large, but it can also be a bug. Classic bug: updating with a plus instead of a minus, $w_1 := w_1 + \alpha \frac{\partial J}{\partial w_1}$, which walks away from the minimum. The update must subtract.

## Debugging tip

With a small enough $\alpha$, a correct implementation decreases $J$ on **every** iteration. So if gradient descent is misbehaving, set $\alpha$ to a very small number and check: if $J$ still sometimes increases, there is a bug in the code. This tiny $\alpha$ is only for debugging, it is far too slow for real training.

## How to pick alpha

Too small means very slow convergence; too large means no convergence. So try a range of values, roughly **3x apart**:

$$\alpha = 0.001,\; 0.003,\; 0.01,\; 0.03,\; 0.1,\; \dots$$

For each one, run gradient descent for a handful of iterations and plot $J$ versus iterations. Find a value that is too small and one that is too large, then pick the largest $\alpha$ that still decreases $J$ rapidly and consistently, or something slightly smaller than that.

Learning curves for a few alphas, and the two warning-sign shapes:

![](../Charts/chart-learning-rate-choice.png)

## Try it yourself

1. You try $\alpha = 0.001, 0.003, 0.01, 0.03, 0.1$. At $0.1$ the cost oscillates. Which value do you pick, roughly?
2. With $\alpha$ set extremely small, $J$ still increases on some iterations. What does that tell you?

## Links

- Previous: [[07 - Checking gradient descent for convergence]]
- Next: [[09 - Feature engineering]]
