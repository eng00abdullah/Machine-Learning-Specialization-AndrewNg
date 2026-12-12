# Why do we need activation functions

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 5 of 15 (7 min) — Arabic version: [[05 - Why do we need activation functions - عربي]]

## Linear everywhere = just linear regression

Suppose every unit uses the linear activation $g(z)=z$. Take the smallest network: one input $x$, one hidden unit, one output unit.

$$a_1 = g(w_1 x + b_1) = w_1 x + b_1$$
$$a_2 = g(w_2 a_1 + b_2) = w_2(w_1 x + b_1) + b_2 = (w_2 w_1)\,x + (w_2 b_1 + b_2)$$

Set $w = w_2 w_1$ and $b = w_2 b_1 + b_2$: then $a_2 = wx + b$. The two-layer network is exactly a linear regression model. A linear function of a linear function is linear, so stacking more linear layers changes nothing.

The chart below shows a multi-layer linear network collapsing to a single straight line.

![](../Charts/chart-linear-collapse.png)

General cases:

- Linear hidden layers + linear output = **linear regression**.
- Linear hidden layers + sigmoid output = **logistic regression**: $a^{[4]} = \frac{1}{1+e^{-(\vec{w}\cdot\vec{x}+b)}}$ for some $\vec{w}, b$.

Rule of thumb: **never use the linear activation in hidden layers** — use ReLU. The non-linearity is the whole point of the network.

## Try it yourself

1. Redo the collapse with three linear layers. What are $w$ and $b$ in terms of the layer parameters?
2. What model do you get with linear hidden layers and a sigmoid output?

## Links

- Previous: [[04 - Choosing activation functions]]
- Next: [[06 - Multiclass]]
