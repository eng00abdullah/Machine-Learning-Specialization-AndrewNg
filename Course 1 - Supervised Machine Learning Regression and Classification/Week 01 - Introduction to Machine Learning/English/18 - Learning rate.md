# Learning rate

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 18 of 20 (9 min) — Arabic version: [[18 - Learning rate - عربي]]

## Alpha too small: works, but slow

With $\alpha$ tiny (like 0.0000001), every step is minuscule. $J$ does decrease, but you need a huge number of steps to get anywhere near the minimum. Gradient descent works — it is just incredibly slow.

## Alpha too large: overshoot and diverge

Start already close to the minimum, but with $\alpha$ too large the update jumps all the way to the other side, and the cost actually **increases**. Next step jumps back even further, then further again — each step moves you away from the minimum. Gradient descent overshoots, fails to converge, and can **diverge**.

Too small, just right, and too large, side by side:

![](../Charts/chart-learning-rate.png)

## Already at a minimum: nothing happens

Suppose $w = 5$ sits exactly at a local minimum. The tangent there is flat, so the derivative is 0, and the update is $w := w - \alpha \times 0 = w$. With $\alpha = 0.1$: $w := 5 - 0.1 \times 0 = 5$. Gradient descent leaves you at the minimum, which is exactly what you want.

## Steps shrink automatically near the minimum

This is why a fixed $\alpha$ can still converge. Far from the minimum the derivative is large, so steps are big. As you approach, the slope gets gentler, the derivative gets closer to 0, and the steps automatically get smaller — even though $\alpha$ never changes.

## Try it yourself

1. Your cost is increasing every iteration. What is the likely cause and fix?
2. Why does gradient descent not bounce around the minimum forever with a fixed $\alpha$?

## Links

- Previous: [[17 - Gradient descent intuition]]
- Next: [[19 - Gradient descent for linear regression]]
