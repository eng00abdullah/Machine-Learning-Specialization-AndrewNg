# Data in TensorFlow

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 9 of 17 (6 min) — Arabic version: [[09 - Data in TensorFlow - عربي]]

## Why the double square brackets?

NumPy came first, TensorFlow (from Google Brain) much later, and their data conventions are inconsistent. Knowing both keeps your code correct. The coffee input was written `x = np.array([[200, 17]])` — this video explains why.

## Matrices and dimensions

A **matrix** is a 2D array of numbers. Its dimension is written **rows × columns**:

- 2 rows, 3 columns → a 2×3 matrix: `np.array([[1, 2, 3], [4, 5, 6]])` — each inner bracket is one row.
- 4 rows, 2 columns → a 4×2 matrix with 8 numbers.
- Matrices can also be 1×2 or 2×1.

For the coffee features 200 and 17, three different containers hold the same numbers:

- `np.array([[200, 17]])` → **1×2 matrix** (one row, two columns), also called a **row vector**.
- `np.array([[200], [17]])` → **2×1 matrix** (two rows, one column), a **column vector**.
- `np.array([200, 17])` → a **1D array**: no rows or columns, just a list of numbers. This is what Course 1 used for linear/logistic regression.

This diagram shows the three shapes side by side.

![](../Charts/chart-data-shapes.png)

TensorFlow's convention is to represent data as **matrices** (2D), because it was designed for very large datasets and matrices let it be more computationally efficient internally. So the coffee example is a 1×2 matrix: one row (one training example), two columns (two features).

## Tensors and shapes in the coffee network

- `a1 = layer_1(x)` is a **1×3 matrix** (three units). Printing it shows something like `tf.Tensor([[0.2 0.7 0.3]], shape=(1, 3), dtype=float32)`. `float32` means 32-bit floating point numbers.
- A **tensor** is TensorFlow's data type for storing and computing on matrices efficiently. Technically a bit more general than a matrix, but for this course: tensor = matrix.
- Convert back to NumPy with `a1.numpy()`.
- `a2` (one unit) is a **1×1 matrix** — a 2D array with one row and one column holding, say, 0.8. Also convertible with `a2.numpy()`.

The back-and-forth conversion is a bit unfortunate, but the two libraries work well together; just be aware of which representation you are holding.

## Try it yourself

1. What shape is `np.array([[200], [17]])`, and what is it called? What about `np.array([200, 17])`?
2. In the coffee network, what are the shapes of `x`, `a1`, and `a2`, and why?

## Links

- Previous: [[08 - Inference in Code]]
- Next: [[10 - Building a neural network]]
