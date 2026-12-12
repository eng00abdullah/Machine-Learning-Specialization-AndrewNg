# Improved implementation of softmax

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 9 of 15 (6 min) — Arabic version: [[09 - Improved implementation of softmax - عربي]]

## Same math, less round-off

Computers store floating-point numbers with finite precision, so *how* you compute a quantity changes the round-off error. Computing $2/10000$ directly is accurate; computing it as $(1+\tfrac{1}{10000})-(1-\tfrac{1}{10000})$ is slightly off.

The softmax implementation from last video insists on computing the activations $a_j$ as an intermediate step, then $-\log a_y$. If instead you hand TensorFlow the whole expression — loss as a direct function of the $z$'s — it can rearrange terms and avoid very large $e^{z}$ or very small $e^{-z}$ values, giving a more accurate loss.

The recommended code: linear output layer (outputs the **logits** $z_1,\dots,z_{10}$), and fold the softmax into the loss with `from_logits=True`:

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=10, activation="linear"),   # outputs logits z
])
model.compile(loss=SparseCategoricalCrossentropy(from_logits=True))
model.fit(X, y, epochs=100)
```

Same for logistic regression: linear output + `BinaryCrossentropy(from_logits=True)`. There the round-off is usually harmless, but the logits form is still recommended; for softmax it matters more.

Two consequences to remember:

- The model now outputs logits, not probabilities. To get probabilities at prediction time, apply softmax (or sigmoid) to the outputs yourself.
- The code is a bit less readable — when you see `from_logits=True` in someone else's code, this is why.

## Try it yourself

1. What is a logit?
2. After training with `from_logits=True`, what does `model.predict` return, and what extra step gives probabilities?

## Links

- Previous: [[08 - Neural Network with Softmax output]]
- Next: [[10 - Classification with multiple outputs]]
