# Advanced Optimization

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 11 of 15 (10 min) — Arabic version: [[11 - Advanced Optimization - عربي]]

## Adam: adaptive learning rates

Plain gradient descent uses one learning rate $\alpha$ for every parameter:

$$w_j \leftarrow w_j - \alpha\,\frac{\partial J}{\partial w_j}$$

Two failure modes: steps too small and all in the same direction (wastefully slow — you wish $\alpha$ were bigger), or oscillation back and forth across a valley (you wish $\alpha$ were smaller).

The chart below shows both paths, and the smoother path an adaptive method takes.

![](../Charts/chart-adam.png)

**Adam** (Adaptive Moment Estimation) fixes this by keeping a **separate learning rate $\alpha_j$ per parameter** — with $w_1,\dots,w_{10}$ and $b$ that is 11 learning rates. Intuition:

- Parameter keeps moving in roughly the same direction → increase its $\alpha_j$, go faster.
- Parameter keeps oscillating → decrease its $\alpha_j$.

The internal details are beyond this course. In code it is one argument:

```python
model.compile(
    loss=SparseCategoricalCrossentropy(from_logits=True),
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
)
```

Adam still needs an initial global learning rate (here $10^{-3}$); try a few values, larger and smaller. It is more robust to that choice than gradient descent, trains much faster in practice, and is the de facto standard optimizer — the safe default.

## Try it yourself

1. What are the two gradient-descent failure modes Adam addresses?
2. How many learning rates does Adam maintain for a model with 1,000 parameters?

## Links

- Previous: [[10 - Classification with multiple outputs]]
- Next: [[12 - Additional Layer Types]]
