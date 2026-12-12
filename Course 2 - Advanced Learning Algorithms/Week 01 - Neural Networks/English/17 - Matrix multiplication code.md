# Matrix multiplication code

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 17 of 17 (6 min, optional) — Arabic version: [[17 - Matrix multiplication code - عربي]]

## Matmul in NumPy

With $A$ and $W$ as 2D NumPy arrays from the earlier examples:

```python
AT = A.T                  # transpose: columns of A laid out as rows
Z = np.matmul(AT, W)      # matrix multiplication
# equivalently: Z = AT @ W
```

`A.T` is NumPy's transpose. `np.matmul(AT, W)` computes the product; `AT @ W` is an alternative spelling you will see in other people's code, but this course uses `np.matmul` for clarity.

## The vectorized layer, with real numbers

Coffee example again: input $A^T = [[200, 17]]$ (1×2), parameters stacked in columns forming the 2×3 matrix $W$, biases as the 1×3 matrix $B = [[-1, 1, 2]]$. Then

$$Z = A^T W + B = [165,\ -531,\ 900]$$

because: input dotted with the first column of $W$, plus $b_1$, gives 165; with the second column plus $b_2$ gives -531; with the third plus $b_3$ gives 900. These are $z^{[1]}_1, z^{[1]}_2, z^{[1]}_3$. Applying the sigmoid element-wise:

$$A = g(Z) = [g(165),\ g(-531),\ g(900)] = [1,\ 0,\ 1]$$

since sigmoid(165) is so close to 1 (and sigmoid(-531) so close to 0) that they round to exactly 1 and 0.

## The code

```python
def dense_vectorized(A_in, W, B):
    Z = np.matmul(A_in, W) + B
    A_out = sigmoid(Z)        # element-wise
    return A_out
```

One naming note: in the TensorFlow convention the input matrix is called `A_in` rather than $A^T$, because individual examples are laid out in **rows** of the matrix $X$ rather than columns of $X^T$. Same computation, different name.

That is the whole vectorized implementation: a few lines of code, plus a huge speed bonus because modern computers (especially GPUs) do matrix multiplication extremely efficiently. Ng's remark: the first time he understood and used the vectorized implementation, it ran blazingly faster than anything he had done before.

That ends Week 1: you now know inference and forward propagation, in math, in TensorFlow, from scratch, and vectorized. Next week: training a neural network.

## Try it yourself

1. Why does $g([165, -531, 900])$ come out as exactly $[1, 0, 1]$?
2. What are the two ways to write matrix multiplication in NumPy, and which does this course use?

## Links

- Previous: [[16 - Matrix multiplication rules]]
