# Vectorization part 1

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 2 of 14 (6 min) — Arabic version: [[02 - Vectorization part 1 - عربي]]

## What vectorization is

**Vectorization** means writing the computation as operations on whole vectors instead of element by element. It has two benefits:

1. Your code becomes much shorter and easier to read.
2. It runs much faster, because NumPy can use the parallel hardware in your CPU (or a GPU) behind the scenes.

We use **NumPy**, the standard numerical library in Python and machine learning. Note Python counts from 0: with $n = 3$, the math indices $w_1, w_2, w_3$ become `w[0]`, `w[1]`, `w[2]` in code.

## Three ways to compute the prediction

Math: $f_{\vec{w},b}(\vec{x}) = \sum_{j=1}^{n} w_j x_j + b$.

Way 1, written out by hand — hopeless when $n$ is 100 or 100,000:

```python
f = w[0]*x[0] + w[1]*x[1] + w[2]*x[2] + b
```

Way 2, a for loop — shorter, but still not vectorized, so still slow:

```python
f = 0
for j in range(n):        # j goes 0, 1, ..., n-1 (n not included)
    f += w[j] * x[j]
f += b
```

Way 3, vectorized — one line, and fast:

```python
f = np.dot(w, x) + b
```

`np.dot(w, x)` is the vectorized dot product. When $n$ is large it is much faster than the loop, because the multiplications happen in parallel instead of one after another.

## Try it yourself

1. In Python, what values does `range(n)` produce for $n = 3$? Why does the loop not use $j = 3$?
2. Which of the three versions would you use with $n = 100{,}000$ features, and why?

## Links

- Previous: [[01 - Multiple features]]
- Next: [[03 - Vectorization part 2]]
