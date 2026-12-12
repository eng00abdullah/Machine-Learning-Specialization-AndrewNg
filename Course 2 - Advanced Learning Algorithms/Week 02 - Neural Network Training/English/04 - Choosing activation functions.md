# Choosing activation functions

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 4 of 15 (7 min) — Arabic version: [[04 - Choosing activation functions - عربي]]

## Output layer: let $y$ decide

| Problem | $y$ | Output activation |
|---|---|---|
| Binary classification | 0 or 1 | sigmoid (predicts $P(y=1)$) |
| Regression, either sign | positive or negative (e.g. stock price change) | linear |
| Regression, non-negative | $\ge 0$ (e.g. house price) | ReLU |

## Hidden layers: default to ReLU

ReLU is by far the most common hidden-layer choice today; sigmoid in hidden layers is mostly history. Two reasons:

1. **Cheaper**: $\max(0,z)$ versus an exponential and a reciprocal.
2. **Less flat** (the important one): sigmoid is flat on both sides, ReLU only on the left. Flat regions mean tiny gradients, which slow gradient descent down.

The chart below compares where each function goes flat.

![](../Charts/chart-flat-regions.png)

In code, hidden layers just switch the string:

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=1,  activation="sigmoid"),   # binary output
])
# linear output: activation="linear" ; ReLU output: activation="relu"
```

Other activations exist (tanh, LeakyReLU, swish) and occasionally help — LeakyReLU sometimes beats ReLU — but sigmoid/linear/ReLU cover the vast majority of applications.

## Try it yourself

1. Pick output activations for: spam or not; tomorrow's temperature change; delivery time in minutes.
2. Why does flatness slow learning?

## Links

- Previous: [[03 - Alternatives to the sigmoid activation]]
- Next: [[05 - Why do we need activation functions]]
