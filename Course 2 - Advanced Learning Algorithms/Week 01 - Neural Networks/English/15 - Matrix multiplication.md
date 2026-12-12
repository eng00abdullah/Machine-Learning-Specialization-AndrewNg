# Matrix multiplication

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 15 of 17 (9 min, optional) — Arabic version: [[15 - Matrix multiplication - عربي]]

## Dot product of two vectors

Multiply corresponding elements and add them up. For $\vec{a} = [1, 2]$ and $\vec{w} = [3, 4]$:

$$z = \vec{a} \cdot \vec{w} = 1 \times 3 + 2 \times 4 = 3 + 8 = 11$$

In general, multiply first elements together, second elements together, and so on, then sum all the products.

## Transpose: column vector becomes row vector

The **transpose** of a vector lays its elements on their side: column vector $\vec{a} = [1, 2]$ becomes the row vector $\vec{a}^T$, a 1×2 matrix. Then

$$z = \vec{a}^T \vec{w}$$

is exactly the same computation as the dot product $\vec{a} \cdot \vec{w}$ — two ways of writing the same thing. This is the key to understanding matrix multiplication.

## Vector × matrix

Take $\vec{a}^T = [1, 2]$ (1×2) and a 2×2 matrix $W$ whose columns are $\vec{w}_1 = [3, 4]$ and $\vec{w}_2 = [5, 6]$, i.e. $W = \begin{bmatrix} 3 & 5 \\ 4 & 6 \end{bmatrix}$. Then $Z = \vec{a}^T W$ is a 1×2 matrix:

- First element: $\vec{a}^T$ dot first column of $W$ = $1 \times 3 + 2 \times 4 = 11$.
- Second element: $\vec{a}^T$ dot second column of $W$ = $1 \times 5 + 2 \times 6 = 17$.

$$Z = [11,\ 17]$$

## Matrix × matrix

A matrix is just vectors stacked in columns. Let $A$ have columns $\vec{a}_1 = [1, 2]$ and $\vec{a}_2 = [-1, -2]$. Transposing lays each column on its side, one at a time: $A^T$ has rows $\vec{a}_1^T = [1, 2]$ and $\vec{a}_2^T = [-1, -2]$.

Useful way to think: see a matrix as its **columns** grouped together; see a transposed matrix as its **rows** grouped together.

To compute $Z = A^T W$, do the vector×matrix computation once per row of $A^T$:

- Row 1: $[1, 2]$ with $W$ → $[11, 17]$ (as above).
- Row 2: $[-1, -2]$ with $W$ → first element $(-1)(3) + (-2)(4) = -11$; second $(-1)(5) + (-2)(6) = -17$.

$$A^T W = \begin{bmatrix} 11 & 17 \\ -11 & -17 \end{bmatrix}$$

So matrix multiplication is a lot of dot products between vectors, ordered to build the output $Z$ one element at a time. Next video: the general rules and shape requirements. (`week01_code.py` verifies all of these numbers.)

## Try it yourself

1. Compute $[2, -1] \cdot [3, 5]$ by hand.
2. In $A^T W$, which row of $A^T$ and which column of $W$ produce the element in row 2, column 1 of $Z$?

## Links

- Previous: [[14 - How neural networks are implemented efficiently]]
- Next: [[16 - Matrix multiplication rules]]
