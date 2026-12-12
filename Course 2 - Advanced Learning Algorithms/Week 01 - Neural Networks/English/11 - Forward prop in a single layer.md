# Forward prop in a single layer

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 11 of 17 (8 min) — Arabic version: [[11 - Forward prop in a single layer - عربي]]

## Implementing it yourself

How would you implement forward propagation from scratch in Python? Besides intuition about what TensorFlow/PyTorch do under the hood, someday someone may build an even better framework — and they would need exactly this. The code appears again in the labs; the goal here is to be able to read and understand it, not memorize every line.

We use the coffee roasting network (2 inputs → 3 hidden units → 1 output) and **1D arrays** for all vectors and parameters (single square brackets), unlike TensorFlow's 2D matrices.

## Naming convention in code

Superscripts and subscripts become underscores: $a^{[1]}_1$ is written `a1_1`, $\vec{w}^{[2]}_1$ is `w2_1`, $b^{[1]}_2$ is `b1_2`. The first number is the layer, the second is the unit.

## Neuron by neuron

For the coffee input $\vec{x} = [200, 17]$, layer 1's parameters are $\vec{w}^{[1]}_1 = [1, -2]$, $b^{[1]}_1 = -1$; $\vec{w}^{[1]}_2 = [-3, 4]$, $b^{[1]}_2 = 1$; $\vec{w}^{[1]}_3 = [5, -6]$, $b^{[1]}_3 = 2$. Each unit computes $z = \vec{w} \cdot \vec{x} + b$, then $a = g(z)$:

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([200.0, 17.0])

w1_1 = np.array([1.0, -2.0]);  b1_1 = -1.0
z1_1 = np.dot(w1_1, x) + b1_1     # 165
a1_1 = sigmoid(z1_1)              # ~1

w1_2 = np.array([-3.0, 4.0]);  b1_2 = 1.0
z1_2 = np.dot(w1_2, x) + b1_2     # -531
a1_2 = sigmoid(z1_2)              # ~0

w1_3 = np.array([5.0, -6.0]);  b1_3 = 2.0
z1_3 = np.dot(w1_3, x) + b1_3     # 900
a1_3 = sigmoid(z1_3)              # ~1

a1 = np.array([a1_1, a1_2, a1_3])  # [1, 0, 1]
```

(The $z$ values 165, -531, 900 and activations 1, 0, 1 are confirmed in the optional videos 14 and 17; `week01_code.py` reproduces them exactly.)

Then layer 2 the same way: $z = \vec{w}^{[2]}_1 \cdot \vec{a}^{[1]} + b^{[2]}_1$, $a^{[2]}_1 = g(z)$. That is all of forward prop in plain Python and NumPy.

## The problem with this style

It works, but every neuron is hard-coded with its own lines of code. For a bigger network that becomes unmanageable. Next video: a general `dense` function that handles any layer, instead of hard-coding each neuron.

## Try it yourself

1. What does the variable name `w2_1` mean in terms of layers and units?
2. Why is hard-coding each neuron a bad approach for large networks?

## Links

- Previous: [[10 - Building a neural network]]
- Next: [[12 - General implementation of forward propagation]]
