# Computation graph

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 14 of 15 (8 min, optional) — Arabic version: [[14 - Computation graph - عربي]]

## Computation graph: forward left-to-right, backprop right-to-left (optional)

A **computation graph** breaks the cost calculation into small nodes connected by arrows. Tiny example: one linear unit $a = wx+b$, cost $J=\tfrac12(a-y)^2$, single example $x=-2$, $y=2$, parameters $w=2$, $b=8$.

Forward propagation (left to right):

$$c = wx = -4, \qquad a = c+b = 4, \qquad d = a-y = 2, \qquad J = \tfrac12 d^2 = 2$$

Backpropagation (right to left) asks, node by node, "if this quantity goes up by $\epsilon=0.001$, how much does $J$ go up?"

- $\partial J/\partial d = 2$ (since $J=\tfrac12 d^2$, derivative is $d=2$)
- $a$ up by $\epsilon$ ⇒ $d$ up by $\epsilon$ ⇒ $J$ up by $2\epsilon$, so $\partial J/\partial a = 2$
- Similarly $\partial J/\partial c = 2$ and $\partial J/\partial b = 2$
- $w$ up by $\epsilon$ ⇒ $c=wx$ changes by $x\epsilon=-2\epsilon$ ⇒ $J$ changes by $2\cdot(-2\epsilon)=-4\epsilon$, so $\partial J/\partial w = -4$

Each step multiplies the local effect by the derivative already computed downstream — this is the chain rule, whether or not you use that name. Check: $w=2.001$ gives $J=1.996002$, down by about $4\epsilon$. Correct.

The chart below shows the graph with forward values and backprop derivatives.

![](../Charts/chart-computation-graph.png)

## Why right-to-left is efficient

Intermediate derivatives get reused: $\partial J/\partial a$ is computed once and used for both $\partial J/\partial w$ and $\partial J/\partial b$. With $n$ graph nodes and $p$ parameters, backprop costs roughly $n+p$ steps instead of $n\times p$. For $n=10{,}000$ nodes and $p=100{,}000$ parameters: $110{,}000$ steps instead of a billion. That efficiency is why backprop on a computation graph is how TensorFlow/PyTorch compute derivatives.

## Try it yourself

1. Verify $\partial J/\partial b = 2$ by nudging $b$ to $8.001$.
2. Why can't you efficiently compute $\partial J/\partial w$ first, left to right?

## Links

- Previous: [[13 - What is a derivative]]
- Next: [[15 - Larger neural network example]]
