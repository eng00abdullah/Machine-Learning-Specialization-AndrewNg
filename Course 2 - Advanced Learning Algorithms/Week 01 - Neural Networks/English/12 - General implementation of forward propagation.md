# General implementation of forward propagation

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 12 of 17 (9 min) — Arabic version: [[12 - General implementation of forward propagation - عربي]]

## Stack parameters into a matrix

Instead of separate $\vec{w}$ vectors per neuron, stack them as **columns** of one matrix $W$. For the coffee layer 1 (3 units, 2 inputs each), $W^{[1]}$ is 2×3: first column $\vec{w}^{[1]}_1$, second $\vec{w}^{[1]}_2$, third $\vec{w}^{[1]}_3$. The biases stack into a 1D array $\vec{b} = [-1, 1, 2]$.

## The dense function

Write one function that implements a single dense layer: inputs are the previous layer's activations $\vec{a}_{in}$ (could be $\vec{a}^{[0]} = \vec{x}$ or a later layer's output) and the parameters $W$, $\vec{b}$; output is this layer's activation vector.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def dense(a_in, W, b):
    units = W.shape[1]          # number of columns = number of units
    a_out = np.zeros(units)     # initialize output, e.g. [0, 0, 0]
    for j in range(units):
        w = W[:, j]             # j-th column of W = unit j's parameters
        z = np.dot(w, a_in) + b[j]
        a_out[j] = sigmoid(z)
    return a_out
```

Step by step: `W.shape[1]` is the number of columns, i.e. the number of units (3 here). The output array starts as zeros with one slot per unit. The loop runs $j = 0, 1, 2$ (Python indexes from 0), pulls out column $j$ of $W$ with `W[:, j]`, computes $z = \vec{w} \cdot \vec{a}_{in} + b_j$, and stores $g(z)$. After the loop, all activation values are filled in.

## Stringing layers together

Forward propagation for a whole network is then just repeated `dense` calls:

```python
def sequential(x, W1, b1, W2, b2, W3, b3, W4, b4):
    a1 = dense(x, W1, b1)
    a2 = dense(a1, W2, b2)
    a3 = dense(a2, W3, b3)
    a4 = dense(a3, W4, b4)
    f_x = a4
    return f_x
```

Note the capitalization convention from linear algebra: uppercase $W$ for a **matrix**, lowercase for vectors and scalars.

## Why bother, if TensorFlow exists?

Even when using powerful libraries, knowing how it works under the hood makes you far more effective at debugging. When Ng runs ML algorithms, they often do not work the first time — and the ability to think through what the code is doing, what might need changing, and what is likely to work is a key part of being an effective ML engineer.

This is the last required code video of the week. Next is a discussion video on neural networks and AGI, then optional videos on efficient (vectorized) implementation.

## Try it yourself

1. In `dense`, why is the number of units `W.shape[1]` and not `W.shape[0]`?
2. What does `W[:, j]` return, and which neuron does it belong to?

## Links

- Previous: [[11 - Forward prop in a single layer]]
- Next: [[13 - Is there a path to AGI]]
