# Training Details

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 2 of 15 (10 min) — Arabic version: [[02 - Training Details - عربي]]

## Training = the same three steps as logistic regression

Training a neural network follows exactly the recipe used for logistic regression in Course 1:

**Step 1 — specify how the output is computed.** For logistic regression: $f_{\vec{w},b}(\vec{x}) = g(\vec{w}\cdot\vec{x}+b)$. For the network, the `Sequential` code specifies the architecture (25, 15, 1 units, sigmoid) and therefore all parameters $W^{[1]},b^{[1]},W^{[2]},b^{[2]},W^{[3]},b^{[3]}$ and how $a^{[3]} = f(\vec{x})$ is computed from them.

**Step 2 — specify the loss and cost.** For 0/1 digits, the loss on one example is the same as logistic regression:

$$\text{loss} = -y\log f(\vec{x}) - (1-y)\log\big(1-f(\vec{x})\big)$$

TensorFlow calls this **binary crossentropy**: "crossentropy" is the statistical name of the function, "binary" because $y$ is 0 or 1. The cost $J(W,B)$ is the average loss over all $m$ training examples, where capital $W,B$ collect every layer's parameters. For regression you would instead compile with a squared-error loss, $\tfrac12(f(\vec{x})-y)^2$, i.e. `MeanSquaredError`.

> [!note] Keras note
> Keras started as a separate library and was later merged into TensorFlow — that is why the loss lives at `tf.keras.losses.BinaryCrossentropy`. Nobody memorizes all these names; looking them up is normal.

**Step 3 — minimize the cost.** Gradient descent updates every parameter:

$$w^{[l]}_j \leftarrow w^{[l]}_j - \alpha\,\frac{\partial J(W,B)}{\partial w^{[l]}_j}, \qquad b^{[l]}_j \leftarrow b^{[l]}_j - \alpha\,\frac{\partial J(W,B)}{\partial b^{[l]}_j}$$

The derivatives are computed by **backpropagation** (optional videos 13–15), and `model.fit(X, y, epochs=100)` runs all of it. Later this week: Adam, a faster optimizer than plain gradient descent.

## Why libraries, and why still understand

Mature libraries (TensorFlow, PyTorch) are how almost everyone builds networks now — like calling a sorting or square-root library instead of writing your own. But understanding the three steps is what lets you fix things when the library output looks wrong.

## Try it yourself

1. Map the three training steps onto the three lines of TensorFlow code.
2. What changes if the problem is regression instead of binary classification?

## Links

- Previous: [[01 - TensorFlow implementation]]
- Next: [[03 - Alternatives to the sigmoid activation]]
