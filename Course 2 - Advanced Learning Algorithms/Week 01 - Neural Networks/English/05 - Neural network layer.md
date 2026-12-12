# Neural network layer

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 5 of 17 (12 min) — Arabic version: [[05 - Neural network layer - عربي]]

## The building block

A layer of neurons is the fundamental building block of most modern neural networks. Learn to construct one layer, and you can stack layers into a large network. We zoom into the demand prediction network: 4 input features → hidden layer of 3 neurons → output layer of 1 neuron.

## Computing the hidden layer

Each of the three neurons is a little logistic regression unit with its own parameters $w$ and $b$. Neuron 1 has parameters $\vec{w}_1, b_1$ and computes

$$a_1 = g(\vec{w}_1 \cdot \vec{x} + b_1), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

where $z = \vec{w}_1 \cdot \vec{x} + b_1$ is the familiar logistic regression quantity and $g$ is the sigmoid function. Say $a_1 = 0.3$ — a 0.3 chance the shirt is perceived as highly affordable. Similarly:

$$a_2 = g(\vec{w}_2 \cdot \vec{x} + b_2) = 0.7 \quad\text{(awareness)}, \qquad a_3 = g(\vec{w}_3 \cdot \vec{x} + b_3) = 0.2 \quad\text{(perceived quality)}$$

The three numbers form the activation vector $\vec{a} = [0.3,\ 0.7,\ 0.2]$, passed to the output layer.

This chart shows the sigmoid $g(z)$ with the video's activation values marked on it.

![](../Charts/chart-sigmoid.png)

## Layer notation: superscript [l]

With multiple layers, number them: the hidden layer is **layer 1**, the output layer is **layer 2**, and the input layer is sometimes called **layer 0**. (Modern networks can have dozens or even hundreds of layers.) A superscript in square brackets marks which layer a quantity belongs to:

- $\vec{a}^{[1]}$ = activation vector output by layer 1; $a^{[1]}_1, a^{[1]}_2, a^{[1]}_3$ are its three entries.
- $\vec{w}^{[1]}_1, b^{[1]}_1$ = parameters of the first unit in layer 1, and so on.

Whenever you see $^{[1]}$ it means "associated with layer 1"; $^{[2]}$ means layer 2, etc. The notation looks cluttered at first, but that is all it means.

## Computing the output layer

Layer 2's input is layer 1's output, $\vec{a}^{[1]} = [0.3, 0.7, 0.2]$. With a single neuron it computes

$$a^{[2]}_1 = g\left(\vec{w}^{[2]}_1 \cdot \vec{a}^{[1]} + b^{[2]}_1\right)$$

Say this gives $0.84$. With one unit, the output is a single number (a scalar), not a vector. Optionally, threshold at 0.5 for a binary prediction: $a^{[2]}_1 > 0.5 \Rightarrow \hat{y} = 1$ (top seller), otherwise $\hat{y} = 0$ — the same thresholding as logistic regression in Course 1.

## Summary

Every layer inputs a vector of numbers, applies a bunch of logistic regression units to it, and outputs another vector of numbers, passed layer to layer until the final output layer produces the prediction. Then threshold at 0.5 or not, depending on whether you want a probability or a yes/no answer.

## Try it yourself

1. In $a^{[1]}_2 = 0.7$, what do the superscript and the subscript each mean?
2. Why is the output layer's result a scalar in this example but the hidden layer's is a vector?

## Links

- Previous: [[04 - Example Recognizing Images]]
- Next: [[06 - More complex neural networks]]
