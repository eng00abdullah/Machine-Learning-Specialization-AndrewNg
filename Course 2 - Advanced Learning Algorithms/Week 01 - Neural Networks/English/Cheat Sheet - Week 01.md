# Cheat Sheet - Week 01: Neural Networks

Course: Advanced Learning Algorithms (Andrew Ng, Coursera)

## Big picture

- Neural network = layers of simple units (neurons), each a logistic-regression-like computation. Also called deep learning.
- **Inference** = using an already-trained network to make predictions (this week). **Training** = learning the parameters from labeled data (next week).
- History: 1950s start, 1980s-90s digit recognition, late-90s decline, resurgence from ~2005 as "deep learning". Speech first, ImageNet 2012 for vision, then NLP.
- Why now: (1) huge digital datasets — traditional ML plateaus with more data, large networks keep improving; (2) fast hardware, especially GPUs.
- Do not take the brain analogy literally: artificial neurons are far simpler than biological ones, and we barely understand the brain.

## Neuron and activation

- One neuron = one logistic regression unit: takes numbers in, outputs one number.
- Activation $a$ = a unit's output (how strongly it "fires" downstream).

$$a = g(\vec{w} \cdot \vec{x} + b), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

- $g$ is the **activation function** (sigmoid so far; others next week).

## Layers

- **Layer** = grouping of neurons taking the same inputs, outputting numbers together.
- **Input layer** (layer 0) = the feature vector $\vec{x} = \vec{a}^{[0]}$. **Hidden layers** = middle layers; their correct values are not in the training set, hence "hidden". **Output layer** = final layer.
- Counting layers: hidden + output, input not counted. 3 hidden + 1 output = "4-layer network".
- Every unit sees **every** value from the previous layer (dense layer). It learns to ignore irrelevant inputs via its parameters.
- Intuition: a neural network is logistic regression that **learns its own features** instead of manual feature engineering. Demand example: price/shipping/marketing/quality -> affordability, awareness, perceived quality -> P(top seller). Video values: $\vec{a}^{[1]} = [0.3, 0.7, 0.2]$, $a^{[2]} = 0.84$.
- Architecture = number of hidden layers + units per layer; affects performance. Multi-layer network = multilayer perceptron.
- Face recognition hierarchy (learned, not programmed): layer 1 short edges -> layer 2 face parts (eye, nose corner, ear) -> layer 3 whole face shapes. Same algorithm on cars learns car parts/shapes. 1000x1000 image = 1,000,000 pixel features (0-255).

## Notation and the layer formula

- Superscript $[l]$ = layer $l$. Subscript $j$ = unit $j$. $\vec{a}^{[0]} = \vec{x}$.

$$a^{[l]}_j = g\left(\vec{w}^{[l]}_j \cdot \vec{a}^{[l-1]} + b^{[l]}_j\right)$$

- Example: $a^{[3]}_2 = g(\vec{w}^{[3]}_2 \cdot \vec{a}^{[2]} + b^{[3]}_2)$ — parameters from layer 3, input vector from layer 2.
- Binary prediction: threshold final activation at 0.5 -> $\hat{y} \in \{0, 1\}$.

## Forward propagation (inference)

- Compute $\vec{a}^{[1]}$, then $\vec{a}^{[2]}$, ... left to right until the output. Output also written $f(\vec{x})$.
- Digit example: 8x8 image = 64 inputs -> 25 units -> 15 units -> 1 unit. Shapes: $\vec{x}$ (64) -> $\vec{a}^{[1]}$ (25) -> $\vec{a}^{[2]}$ (15) -> $a^{[3]}$ scalar.
- Typical architecture: more units early, fewer near the output.
- Opposite direction: backpropagation, used for training (next week).

## TensorFlow code

```python
x = np.array([[200.0, 17.0]])                    # 1x2 matrix, double brackets
layer_1 = Dense(units=3, activation="sigmoid")   # dense = fully connected
a1 = layer_1(x)                                  # layer is a function; a1 is 1x3
layer_2 = Dense(units=1, activation="sigmoid")
a2 = layer_2(a1)                                 # 1x1
yhat = 1 if a2 >= 0.5 else 0
```

- Coffee example: temperature + duration -> good/bad coffee; good only in a small triangle (too cold/short = undercooked, too hot/long = burnt). Example point: 200 C, 17 min. Illustrative activations: a1 = [0.2, 0.7, 0.3], a2 = 0.8.
- Sequential style (convention: layers directly inside, no layer_1/layer_2 variables):

```python
model = Sequential([Dense(units=3, activation="sigmoid"),
                    Dense(units=1, activation="sigmoid")])
model.compile(...)        # next week
model.fit(X, y)           # train
model.predict(X_new)      # inference / forward prop
```

- Digit model: Dense(25) -> Dense(15) -> Dense(1), all sigmoid.

## Data shapes: NumPy vs TensorFlow

- Matrix dimension = rows x columns. `[[1,2,3],[4,5,6]]` is 2x3.
- `np.array([[200, 17]])` = 1x2 row vector. `np.array([[200],[17]])` = 2x1 column vector. `np.array([200, 17])` = 1D array (Course 1 style, no rows/columns).
- TensorFlow convention: data as 2D matrices (efficient on large datasets). One example = one row.
- Tensor = TensorFlow's matrix container. `a1` prints as shape (1, 3), dtype float32. Convert with `a1.numpy()`. Single-unit output `a2` is a 1x1 matrix.

## Forward prop from scratch (NumPy)

- Code naming: $a^{[1]}_1$ -> `a1_1`, $\vec{w}^{[2]}_1$ -> `w2_1` (layer_unit).
- Coffee layer 1 params: w1_1=[1,-2], b=-1; w1_2=[-3,4], b=1; w1_3=[5,-6], b=2. With x=[200,17]: z = [165, -531, 900], a^[1] = [1, 0, 1].
- General dense layer: stack unit weight vectors as **columns** of matrix $W$; biases in vector $\vec{b}$.

```python
def dense(a_in, W, b):
    units = W.shape[1]        # columns of W = number of units
    a_out = np.zeros(units)
    for j in range(units):
        w = W[:, j]           # j-th column
        z = np.dot(w, a_in) + b[j]
        a_out[j] = sigmoid(z)
    return a_out

a1 = dense(x, W1, b1); a2 = dense(a1, W2, b2)   # string layers together
```

- Capital $W$ = matrix; lowercase = vectors/scalars.

## Vectorized implementation (optional videos)

- Vectorization = replacing loops with matrix multiplication; GPUs/CPUs are very good at matmul. This is why deep learning scales.
- Everything becomes 2D: $Z = A_{in} W + B$, then $A_{out} = g(Z)$ element-wise.

```python
def dense_vectorized(A_in, W, B):
    Z = np.matmul(A_in, W) + B
    return sigmoid(Z)
```

- Coffee check: $[[200,17]] @ W + [[-1,1,2]] = [[165, -531, 900]]$, sigmoid -> $[[1, 0, 1]]$ (sigmoid(165) rounds to 1, sigmoid(-531) to 0).
- NumPy: transpose `A.T`; matmul `np.matmul(AT, W)` or `AT @ W` (course uses np.matmul).

## Matrix multiplication rules

- Dot product: $[1,2] \cdot [3,4] = 3 + 8 = 11$. Also $z = \vec{a}^T \vec{w}$ (transpose lays a column vector on its side).
- Vector x matrix: $[1,2]$ with $W$ columns $[3,4]$, $[5,6]$ -> $[11, 17]$ (dot with each column).
- Matrix x matrix: $Z_{ij}$ = row $i$ of first matrix dot column $j$ of second. Think of a matrix as columns, its transpose as rows.
- Example: $A^T$ rows $[1,2]$, $[-1,-2]$; $W$ columns $[3,4]$, $[5,6]$ -> $A^T W = [[11, 17], [-11, -17]]$.
- Shape rule: $(m \times n) @ (n \times p) = (m \times p)$. Inner dimensions must match (dot products need equal lengths); output takes the outer dimensions. E.g. $(3 \times 2) @ (2 \times 4) = (3 \times 4)$.
- Video checks: $Z_{11} = 11$, $Z_{32} = [0.1,0.2]\cdot[5,6] = 1.7$, $Z_{23} = [-1,-2]\cdot[7,8] = -23$.

## AGI discussion

- ANI (narrow: one task, huge value now) vs AGI (anything a human can do). ANI progress does not imply AGI progress; confusing them creates hype.
- Simulating the brain is a hard path: artificial neurons are far simpler than real ones, and we barely understand the brain.
- One learning algorithm hypothesis: same brain tissue learns to see/hear/feel depending on input data (auditory cortex rewired to images learns to see). Brain is plastic; maybe one/few algorithms underlie intelligence. Unproven, timeline unknown.
