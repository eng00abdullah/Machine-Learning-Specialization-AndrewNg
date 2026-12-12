# Cheat Sheet - Week 02: Neural Network Training

Course: Advanced Learning Algorithms (Andrew Ng, Coursera)

## Training in TensorFlow: three steps

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=1,  activation="sigmoid"),
])
model.compile(loss=BinaryCrossentropy())   # step 2: loss
model.fit(X, y, epochs=100)                # step 3: train
```

1. Specify model (architecture = how output is computed, forward prop).
2. Compile with a loss; cost $J(W,B)$ = average loss over $m$ examples.
3. Fit: minimize $J$ over all parameters. `epochs` = number of learning-algorithm steps.

Same recipe as logistic regression: specify $f(\vec{x})$, specify loss/cost, minimize.

## Losses

- Binary classification: $\text{loss}=-y\log f(\vec{x})-(1-y)\log(1-f(\vec{x}))$ = `BinaryCrossentropy`.
- Regression: $\tfrac12(f(\vec{x})-y)^2$ = `MeanSquaredError`.
- Multiclass: $\text{loss}=-\log a_y$ = `SparseCategoricalCrossentropy` (categorical: $y$ is a category; sparse: exactly one category per example).
- Recommended: linear output layer + `from_logits=True` — TensorFlow rearranges the loss expression to reduce floating-point round-off (avoids huge $e^z$ / tiny $e^{-z}$). Model then outputs logits $z$, not probabilities; apply sigmoid/softmax yourself to get probabilities.

## Gradient descent update

$$w^{[l]}_j \leftarrow w^{[l]}_j - \alpha\,\frac{\partial J(W,B)}{\partial w^{[l]}_j}$$

Derivatives computed by backpropagation inside `fit`.

## Activation functions

$$g(z)=\frac{1}{1+e^{-z}}\ \text{(sigmoid)}, \qquad g(z)=\max(0,z)\ \text{(ReLU)}, \qquad g(z)=z\ \text{(linear)}$$

Output layer choice by $y$: binary → sigmoid; regression either sign → linear; regression non-negative → ReLU.
Hidden layers: **ReLU by default**. Cheaper than sigmoid and flat only on the left (sigmoid flat both sides → tiny gradients → slow learning). Others exist: tanh, LeakyReLU, swish.

Linear everywhere collapses: $a_2=w_2(w_1x+b_1)+b_2=(w_2w_1)x+(w_2b_1+b_2)=wx+b$ = linear regression. Linear hidden + sigmoid output = logistic regression. Never use linear in hidden layers.

## Multiclass and softmax

Multiclass: $y\in\{1,\dots,N\}$, estimate $P(y=j)$ for each $j$. Softmax regression (generalizes logistic; $N=2$ reduces to it):

$$z_j=\vec{w}_j\cdot\vec{x}+b_j, \qquad a_j=\frac{e^{z_j}}{\sum_{k=1}^{N}e^{z_k}}, \qquad \sum_j a_j=1, \qquad \text{loss}=-\log a_y$$

Softmax output layer: $N$ output units; each $a_j$ depends on **all** $z$'s (unlike sigmoid/ReLU/linear, element-wise). Digits: 25 → 15 → 10 softmax units.

Multi-label (optional): several labels at once, $\vec{y}$ a vector (car/bus/pedestrian). One network, sigmoid per output unit; outputs need not sum to 1. Or separate networks.

## Adam optimizer

Adaptive Moment Estimation. Separate learning rate $\alpha_j$ per parameter: same direction repeatedly → increase $\alpha_j$; oscillating → decrease $\alpha_j$. Fixes too-small steps and valley oscillation. Still set initial global rate (e.g. $10^{-3}$), try a few values; more robust than gradient descent. De facto standard.

```python
model.compile(loss=..., optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
```

## Convolutional layers

Dense: unit sees all previous activations. Convolutional: unit sees only a limited window. Faster, often less data / less overfitting. EKG: 100 inputs → 9 units seeing windows of 20 ($x_1$–$x_{20}$, $x_{11}$–$x_{30}$, ..., $x_{81}$–$x_{100}$) → 3 units seeing 5 activations each → sigmoid output. Multiple conv layers = CNN. New layer types (transformer, LSTM, attention) are active research.

## Derivatives and backprop intuition (optional)

Derivative: $w$ up by tiny $\epsilon$ ⇒ $J$ up by $k\epsilon$; $k=\partial J/\partial w$. $J=w^2$: derivative $2w$ (6 at $w=3$, 4 at $w=2$, $-6$ at $w=-3$). $w^3\to3w^2$, $w\to1$, $1/w\to-1/w^2$. Slope of tangent line. Partial notation $\partial/\partial w_i$ used throughout.

Computation graph: forward prop left-to-right computes $J$; backprop right-to-left computes derivatives, reusing intermediates (chain rule). Example $x=-2,y=2,w=2,b=8$: $c=-4,a=4,d=2,J=2$; $\partial J/\partial d=\partial J/\partial a=\partial J/\partial c=\partial J/\partial b=2$, $\partial J/\partial w=-4$. Cost $\approx n+p$ steps vs $n\times p$ for nudging each parameter ($n=10^4,p=10^5$: $1.1\times10^5$ vs $10^9$). Frameworks automate this: autodiff.
