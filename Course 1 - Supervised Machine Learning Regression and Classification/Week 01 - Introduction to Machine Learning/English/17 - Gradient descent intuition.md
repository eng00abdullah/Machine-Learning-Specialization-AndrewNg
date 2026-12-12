# Gradient descent intuition

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 17 of 20 (7 min) — Arabic version: [[17 - Gradient descent intuition - عربي]]

## One parameter again

Simplify to minimizing $J(w)$, one parameter (like setting $b = 0$ earlier):

$$w := w - \alpha \frac{d}{dw} J(w)$$

(Strictly this is a partial derivative; Ng just calls it the derivative, and so will we.)

## The derivative is a slope

At a point on the curve, draw the **tangent line** — the straight line that just touches the curve there. Its slope (height divided by width of the little triangle) is the derivative.

**Case 1: start on the right, slope positive.** Say the slope is $2/1 = 2$. Update: $w := w - \alpha \times (\text{positive})$. Since $\alpha > 0$, $w$ decreases — you move left on the graph, $J$ goes down, closer to the minimum. Correct direction.

**Case 2: start on the left, slope negative.** The tangent slopes down to the right; slope maybe $-2/1 = -2$. Update: $w := w - \alpha \times (\text{negative}) = w + \text{something positive}$. So $w$ increases — you move right, $J$ goes down, closer to the minimum. Also correct.

Tangent lines and the direction of the step on both sides of the minimum:

![](../Charts/chart-tangent-derivative.png)

The sign of the derivative automatically points you downhill; $\alpha$ scales how far you go. Next: what happens when $\alpha$ is badly chosen.

## Try it yourself

1. You are at a point where the slope is $+3$ and $\alpha = 0.1$. Does $w$ increase or decrease, and by how much?
2. Why does subtracting a negative derivative move $w$ to the right?

## Links

- Previous: [[16 - Implementing gradient descent]]
- Next: [[18 - Learning rate]]
