# Neural Network with Softmax output

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 8 of 15 (9 min) — Arabic version: [[08 - Neural Network with Softmax output - عربي]]

## Softmax as the output layer

For 10 digits, change the output layer from 1 unit to **10 units with a softmax activation**. Hidden layers compute $\vec{a}^{[1]}, \vec{a}^{[2]}$ as before (now usually ReLU). The output layer computes, for $j=1,\dots,10$:

$$z^{[3]}_j = \vec{w}^{[3]}_j\cdot\vec{a}^{[2]} + b^{[3]}_j, \qquad a^{[3]}_j = \frac{e^{z^{[3]}_j}}{\sum_{k=1}^{10} e^{z^{[3]}_k}}$$

One unusual property: unlike sigmoid/ReLU/linear, where $a_j$ depends only on $z_j$, each softmax activation depends on **all** the $z$'s at once — that is what makes them sum to 1.

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=10, activation="softmax"),
])
model.compile(loss=SparseCategoricalCrossentropy())
model.fit(X, y, epochs=100)
```

The loss name: **categorical** because $y$ is a category, **sparse** because each example has exactly one category (a digit is never both 2 and 7).

> [!warning] Works, but do not use this version
> This code is correct, but the next video shows the recommended form (`from_logits=True`) that computes the same thing with less numerical round-off error.

## Try it yourself

1. Why does each softmax activation depend on all the $z$'s?
2. What do "sparse" and "categorical" each refer to?

## Links

- Previous: [[07 - Softmax]]
- Next: [[09 - Improved implementation of softmax]]
