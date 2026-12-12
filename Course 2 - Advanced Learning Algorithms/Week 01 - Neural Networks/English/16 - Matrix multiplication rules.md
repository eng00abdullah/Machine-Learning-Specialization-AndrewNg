# Matrix multiplication rules

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 16 of 17 (9 min, optional) — Arabic version: [[16 - Matrix multiplication rules - عربي]]

## The general picture

Let $A$ be 2×3, thought of as three column vectors $\vec{a}_1, \vec{a}_2, \vec{a}_3$. Then $A^T$ is 3×2 with rows $\vec{a}_1^T, \vec{a}_2^T, \vec{a}_3^T$. Let $W$ be 2×4 with columns $\vec{w}_1, \vec{w}_2, \vec{w}_3, \vec{w}_4$. The product $Z = A^T W$ is 3×4 — 12 numbers.

The organizing principle:

- Column $j$ of $W$ (i.e. $\vec{w}_j$) determines column $j$ of $Z$.
- Row $i$ of $A^T$ (i.e. $\vec{a}_i^T$) determines row $i$ of $Z$.
- Element $(i, j)$ of $Z$ is the dot product of row $i$ of $A^T$ with column $j$ of $W$:

$$Z_{ij} = \vec{a}_i^T \cdot \vec{w}_j$$

## Worked elements

With $\vec{a}_1 = [1, 2]$, $\vec{a}_2 = [-1, -2]$, $\vec{a}_3 = [0.1, 0.2]$ and $\vec{w}_1 = [3, 4]$, $\vec{w}_2 = [5, 6]$, $\vec{w}_3 = [7, 8]$:

- $Z_{11} = [1, 2] \cdot [3, 4] = 1 \times 3 + 2 \times 4 = 11$.
- $Z_{32}$ (row 3, column 2) $= [0.1, 0.2] \cdot [5, 6] = 0.5 + 1.2 = 1.7$.
- $Z_{23}$ (row 2, column 3) $= [-1, -2] \cdot [7, 8] = -7 - 16 = -23$.

Every element of $Z$ is computed the same way. (`week01_code.py` checks these three values.)

## The shape rule

$A^T$ is 3×2 and $W$ is 2×4. Multiplication is valid only because the **inner dimensions match**: the number of columns of the first matrix (2) equals the number of rows of the second (2). That has to hold because each dot product pairs vectors of the same length — you cannot dot a length-2 vector with a length-3 vector.

The output takes the **outer dimensions**: rows of the first matrix (3) × columns of the second (4), so $Z$ is 3×4.

This diagram shows the shape rule for $(3 \times 2) @ (2 \times 4) = (3 \times 4)$.

![](../Charts/chart-matmul-shapes.png)

> [!tip]- Hint
> Shape checking is the fastest debugging tool for neural network code: before running a matmul, write the two shapes side by side and confirm the inner numbers match; the outer numbers tell you the output shape.

## Try it yourself

1. Can you multiply a 2×5 matrix by a 5×3 matrix? What shape is the result? What about 5×3 by 2×5?
2. Which row and column do you grab to compute $Z_{32}$, and why those?

## Links

- Previous: [[15 - Matrix multiplication]]
- Next: [[17 - Matrix multiplication code]]
