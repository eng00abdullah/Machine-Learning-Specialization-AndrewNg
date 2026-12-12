# How neural networks are implemented efficiently

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 14 of 17 (4 min, optional) — Arabic version: [[14 - How neural networks are implemented efficiently - عربي]]

## Vectorization is why deep learning scales

One reason researchers could scale neural networks up over the last decade: neural networks can be **vectorized** — implemented very efficiently using **matrix multiplications**. Parallel computing hardware, including GPUs and some CPU features, is very good at large matrix multiplications. Without this, deep learning would not be anywhere near its current success and scale.

## From for-loop to matmul

The for-loop `dense` from video 12 computes the coffee layer's three activations one unit at a time (output: 1, 0, 1). The vectorized version makes everything a 2D matrix — input $A_{in}$ (1×2, double square brackets like TensorFlow), $W$ as before, and $B$ as a 1×3 matrix — and replaces the whole loop with a couple of lines:

```python
def dense_vectorized(A_in, W, B):
    Z = np.matmul(A_in, W) + B   # matrix multiplication, then add B
    A_out = sigmoid(Z)           # activation applied element-wise
    return A_out
```

- **`np.matmul`** is how NumPy multiplies two matrices.
- $Z = A_{in} W + B$ computes all units' $z$ values at once.
- The sigmoid $g$ is then applied **element-wise** to the matrix $Z$.
- Every quantity — $A_{in}$, $W$, $B$, $Z$, $A_{out}$ — is now a 2D array (matrix).

This is a very efficient implementation of one forward-prop step through a dense layer. `week01_code.py` runs both versions and checks they agree.

## What is matmul actually doing?

The next two optional videos explain matrix multiplication itself. If you already know vectors, matrices, transposes, and matrix multiplication from linear algebra, you can skim them and jump to the last video, which ties matmul back to this vectorized implementation.

## Try it yourself

1. What replaces the for-loop in the vectorized dense layer, and why is it faster?
2. In the vectorized version, what shape is every quantity ($A_{in}$, $W$, $B$, $Z$, $A_{out}$) in the coffee example?

## Links

- Previous: [[13 - Is there a path to AGI]]
- Next: [[15 - Matrix multiplication]]
