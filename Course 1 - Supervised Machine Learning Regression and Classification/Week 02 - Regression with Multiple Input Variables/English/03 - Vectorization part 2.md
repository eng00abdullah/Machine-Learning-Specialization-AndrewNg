# Vectorization part 2

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 3 of 14 (8 min) — Arabic version: [[03 - Vectorization part 2 - عربي]]

## Why vectorized code is faster

A for loop over $j = 0$ to $15$ does the multiplications one at a time: first index 0, then index 1, and so on, 16 sequential steps.

A vectorized NumPy operation grabs all the values of $\vec{w}$ and $\vec{x}$ and multiplies every pair **at the same time, in parallel**, then adds the results with specialized hardware. Same math, far less time.

Sequential loop versus parallel vectorized operation:

![](../Charts/chart-vectorization.png)

This matters most with large datasets and large models, which is exactly where machine learning lives. Vectorizing is a key step to making algorithms scale.

## Example: updating 16 parameters

Say you have 16 parameters $\vec{w}$ and 16 derivatives stored in a vector $\vec{d}$, and you want $w_j := w_j - 0.1 \, d_j$ for every $j$ (ignoring $b$ for this example).

Without vectorization:

```python
for j in range(16):
    w[j] = w[j] - 0.1 * d[j]
```

With vectorization, one line, all 16 updates in parallel:

```python
w = w - 0.1 * d
```

With 16 features the speed difference is small. With thousands of features and a large training set, it can be the difference between code finishing in a minute or two and code taking many hours.

## Try it yourself

1. Rewrite `for j in range(n): w[j] = w[j] - alpha * d[j]` in vectorized form.
2. Why does the speed gain grow when $n$ and the dataset get bigger?

## Links

- Previous: [[02 - Vectorization part 1]]
- Next: [[04 - Gradient descent for multiple linear regression]]
