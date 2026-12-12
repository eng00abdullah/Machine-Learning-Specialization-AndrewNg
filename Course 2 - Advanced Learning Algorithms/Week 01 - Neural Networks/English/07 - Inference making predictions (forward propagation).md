# Inference making predictions (forward propagation)

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 7 of 17 (6 min) — Arabic version: [[07 - Inference making predictions (forward propagation) - عربي]]

## The example: digit 0 or 1?

Handwritten digit recognition, simplified to binary classification: is this image a 0 or a 1? The image is 8×8, so 64 pixel intensity values (255 = bright white, 0 = black, shades of gray in between). The network has two hidden layers — **25 units**, then **15 units** — and an output layer with one unit giving the chance the digit is 1.

## The sequence of computations

1. **$\vec{x} \to \vec{a}^{[1]}$:** layer 1 computes $\vec{a}^{[1]}$ from the 64 inputs. It has 25 numbers because the layer has 25 units, with parameters $\vec{w}^{[1]}_1 \dots \vec{w}^{[1]}_{25}$ and $b^{[1]}_1 \dots b^{[1]}_{25}$. (Writing $\vec{a}^{[0]}$ instead of $\vec{x}$ means the same thing.)
2. **$\vec{a}^{[1]} \to \vec{a}^{[2]}$:** layer 2 computes $\vec{a}^{[2]}$ from $\vec{a}^{[1]}$, with 15 units and parameters $\vec{w}^{[2]}_1 \dots \vec{w}^{[2]}_{15}$, $b^{[2]}_1 \dots b^{[2]}_{15}$.
3. **$\vec{a}^{[2]} \to a^{[3]}$:** the output layer has one unit, so $a^{[3]}$ is a scalar. Optionally threshold $a^{[3]}_1$ at 0.5 for a binary label: digit 1, yes or no.

Each step is the same layer computation from the last two videos: $a^{[l]}_j = g(\vec{w}^{[l]}_j \cdot \vec{a}^{[l-1]} + b^{[l]}_j)$.

This diagram shows the architecture and the left-to-right flow of activations.

![](../Charts/chart-forward-prop.png)

## Forward propagation

Because the computation goes left to right — start from $\vec{x}$, compute $\vec{a}^{[1]}$, then $\vec{a}^{[2]}$, then $a^{[3]}$ — propagating the activations in the forward direction, the algorithm is called **forward propagation**. The network's output can also be written $f(\vec{x})$, just like linear and logistic regression in Course 1.

Forward propagation is the opposite direction of **backpropagation** (backward propagation), the algorithm used for learning/training, which comes next week.

One architecture note: more hidden units early, fewer as you approach the output (25 → 15 → 1 here), is a pretty typical choice.

With forward propagation you could download parameters someone else trained and posted online, and run inference on your own data. Next: implementing this in TensorFlow.

## Try it yourself

1. In the digit network, how many numbers are in $\vec{a}^{[1]}$, $\vec{a}^{[2]}$, and $a^{[3]}$, and why?
2. What makes this "forward" propagation, and what is the backward version used for?

## Links

- Previous: [[06 - More complex neural networks]]
- Next: [[08 - Inference in Code]]
