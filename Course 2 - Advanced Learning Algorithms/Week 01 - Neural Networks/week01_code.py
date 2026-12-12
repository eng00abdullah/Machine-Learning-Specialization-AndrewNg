# Week 01 - Neural Networks (Course 2: Advanced Learning Algorithms)
# Forward propagation implemented from scratch in NumPy, the way the
# videos build it (videos 7-8, 11-12, 14-17).
# Run: ~/venvs/ml/bin/python week01_code.py
# Needs: pip install numpy
# Note: tensorflow is NOT installed in this environment, so the
# TensorFlow/Keras code from videos 8-10 is reproduced here with the
# equivalent NumPy dense layers from videos 11-12 and 14-17.

import numpy as np


def sigmoid(z):
    """Activation function g(z) = 1 / (1 + e^-z), element-wise."""
    return 1 / (1 + np.exp(-z))


# ---------- 1. Coffee roasting, one neuron at a time (video 11) ----------
# x = [temperature, duration] = [200 C, 17 min].
# Layer 1 parameters from the videos (see also video 17):
#   w1_1 = [1, -2], b1_1 = -1 ; w1_2 = [-3, 4], b1_2 = 1 ;
#   w1_3 = [5, -6], b1_3 = 2
print("1. Coffee roasting, hard-coded neuron by neuron (video 11)")
x = np.array([200.0, 17.0])
w1_1, b1_1 = np.array([1.0, -2.0]), -1.0
w1_2, b1_2 = np.array([-3.0, 4.0]), 1.0
w1_3, b1_3 = np.array([5.0, -6.0]), 2.0
z1_1 = np.dot(w1_1, x) + b1_1
a1_1 = sigmoid(z1_1)
z1_2 = np.dot(w1_2, x) + b1_2
a1_2 = sigmoid(z1_2)
z1_3 = np.dot(w1_3, x) + b1_3
a1_3 = sigmoid(z1_3)
print(f"   z^[1] = [{z1_1:.0f}, {z1_2:.0f}, {z1_3:.0f}]   (video 17: 165, -531, 900)")
a1 = np.array([a1_1, a1_2, a1_3])
print(f"   a^[1] = {np.round(a1, 4)}   (video 14/17: 1, 0, 1)")
# Layer 2: the videos do not give numbers, so these are illustrative.
w2_1, b2_1 = np.array([2.0, 1.0, -1.0]), -0.5
a2 = sigmoid(np.dot(w2_1, a1) + b2_1)
yhat = 1 if a2 >= 0.5 else 0
print(f"   a^[2] = {a2:.4f} -> threshold 0.5 -> y-hat = {yhat} (good coffee)")


# ---------- 2. General dense layer, for-loop version (video 12) ----------
def dense(a_in, W, b):
    """One dense layer: a_in (vector), W (matrix, one column per unit),
    b (vector). Returns the activation vector of this layer."""
    units = W.shape[1]
    a_out = np.zeros(units)
    for j in range(units):
        w = W[:, j]                      # j-th column of W
        z = np.dot(w, a_in) + b[j]
        a_out[j] = sigmoid(z)
    return a_out


# Stack the neuron parameters into a matrix, one column per unit.
W1 = np.array([[1.0, -3.0, 5.0],
               [-2.0, 4.0, -6.0]])       # 2 x 3
b1 = np.array([-1.0, 1.0, 2.0])
W2 = np.array([[2.0], [1.0], [-1.0]])    # 3 x 1
b2 = np.array([-0.5])

print("\n2. Same network with the general dense() function (video 12)")
a1_loop = dense(x, W1, b1)
a2_loop = dense(a1_loop, W2, b2)
print(f"   a^[1] = {np.round(a1_loop, 4)}")
print(f"   a^[2] = {np.round(a2_loop, 4)}")


# ---------- 3. Vectorized dense layer with matmul (videos 14, 17) ----------
def dense_vectorized(A_in, W, B):
    """A_in, W, B are all 2D matrices (TensorFlow convention).
    Z = A_in @ W + B, then sigmoid element-wise."""
    Z = np.matmul(A_in, W) + B
    return sigmoid(Z)


print("\n3. Vectorized version, all 2D matrices (videos 14, 17)")
X = np.array([[200.0, 17.0]])            # 1 x 2, double square brackets
B1 = np.array([[-1.0, 1.0, 2.0]])        # 1 x 3
Z1 = np.matmul(X, W1) + B1
print(f"   Z^[1] = {Z1}   shape {Z1.shape}")
A1 = dense_vectorized(X, W1, B1)
print(f"   A^[1] = {np.round(A1, 4)}   shape {A1.shape}")
B2 = np.array([[-0.5]])
A2 = dense_vectorized(A1, W2, B2)
print(f"   A^[2] = {np.round(A2, 4)}   shape {A2.shape} (1 x 1 matrix)")
print(f"   loop and vectorized agree: {np.allclose(a2_loop, A2[0])}")


# ---------- 4. Demand prediction network (videos 3, 5) ----------
# 4 features -> 3 hidden units -> 1 output. Parameters are illustrative
# (the videos only give the resulting activations 0.3, 0.7, 0.2 -> 0.84).
print("\n4. Demand prediction: 4 features -> 3 hidden -> 1 output (videos 3, 5)")
rng = np.random.default_rng(0)
x_tshirt = np.array([0.8, 0.3, 0.6, 0.9])   # price, shipping, marketing, quality (scaled)
W1_d = rng.normal(0, 1, (4, 3))
b1_d = np.zeros(3)
W2_d = rng.normal(0, 1, (3, 1))
b2_d = np.zeros(1)
a1_d = dense(x_tshirt, W1_d, b1_d)
a2_d = dense(a1_d, W2_d, b2_d)
print(f"   x     = {x_tshirt}")
print(f"   a^[1] = {np.round(a1_d, 3)}  (affordability, awareness, quality)")
print(f"   a^[2] = {np.round(a2_d, 3)}  -> P(top seller), y-hat = {int(a2_d[0] >= 0.5)}")


# ---------- 5. Digit recognition shapes: 64 -> 25 -> 15 -> 1 (video 7) ----------
print("\n5. Handwritten digit network shapes (video 7)")
rng = np.random.default_rng(1)
x_digit = rng.uniform(0, 255, 64) / 255.0    # 8x8 image, scaled
W1_g = rng.normal(0, 0.3, (64, 25)); b1_g = np.zeros(25)
W2_g = rng.normal(0, 0.3, (25, 15)); b2_g = np.zeros(15)
W3_g = rng.normal(0, 0.3, (15, 1));  b3_g = np.zeros(1)
a1_g = dense(x_digit, W1_g, b1_g)
a2_g = dense(a1_g, W2_g, b2_g)
a3_g = dense(a2_g, W3_g, b3_g)
print(f"   x: {x_digit.shape} -> a^[1]: {a1_g.shape} -> a^[2]: {a2_g.shape} "
      f"-> a^[3]: {a3_g.shape}")
print(f"   a^[3] = {a3_g[0]:.3f} (random untrained params, just for shapes)")


# ---------- 6. Matrix multiplication examples (videos 15-16) ----------
print("\n6. Matrix multiplication checks (videos 15-16)")
a = np.array([1.0, 2.0])
w = np.array([3.0, 4.0])
print(f"   [1,2] . [3,4] = {np.dot(a, w):.0f}   (video: 11)")
W = np.array([[3.0, 5.0], [4.0, 6.0]])       # columns w1=[3,4], w2=[5,6]
print(f"   [1,2] @ W = {a @ W}   (video: [11, 17])")
A = np.array([[1.0, -1.0], [2.0, -2.0]])     # columns a1=[1,2], a2=[-1,-2]
print(f"   A^T @ W =\n{A.T @ W}   (video: [[11, 17], [-11, -17]])")
# Video 16: A^T is 3x2, W is 2x4, Z is 3x4.
A16 = np.array([[1.0, -1.0, 0.1], [2.0, -2.0, 0.2]])   # columns a1, a2, a3
W16 = np.array([[3.0, 5.0, 7.0, 9.0], [4.0, 6.0, 8.0, 10.0]])
Z16 = A16.T @ W16
print(f"   shapes: A^T {A16.T.shape} @ W {W16.shape} = Z {Z16.shape}")
print(f"   Z[0,0] = {Z16[0,0]:.1f} (video: 11), Z[2,1] = {Z16[2,1]:.1f} "
      f"(video: 1.7), Z[1,2] = {Z16[1,2]:.1f} (video: -23)")
