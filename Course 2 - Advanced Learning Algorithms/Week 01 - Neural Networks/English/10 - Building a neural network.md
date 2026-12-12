# Building a neural network

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 10 of 17 (8 min) — Arabic version: [[10 - Building a neural network - عربي]]

## The Sequential way

So far forward prop was explicit: create layer 1, compute `a1`, create layer 2, compute `a2`. TensorFlow offers a simpler way: tell it to string the layers together into a network with **`Sequential`**:

```python
model = Sequential([
    Dense(units=3, activation="sigmoid"),
    Dense(units=1, activation="sigmoid"),
])
```

By convention you do not assign the layers to `layer_1`, `layer_2` variables first — you put the `Dense` layers directly inside `Sequential`. That is how other people's TensorFlow code usually looks.

## Train and predict (preview)

With training data stored as a matrix `X` (e.g. 4×2 for four coffee examples) and labels `y` as a 1D array (e.g. `[1, 0, 0, 1]`):

```python
model.compile(...)     # details next week
model.fit(X, y)        # train the network on the data
model.predict(X_new)   # forward prop / inference on a new example
```

- `model.fit(X, y)` trains the sequentially-strung layers on the data.
- `model.predict(X_new)` carries out forward propagation for you and outputs $a^{[2]}$ — no need to pass activations layer by layer yourself.
- `model.compile` takes some parameters explained next week; do not worry about it yet.

The digit network is the same pattern with three layers:

```python
model = Sequential([
    Dense(units=25, activation="sigmoid"),
    Dense(units=15, activation="sigmoid"),
    Dense(units=1, activation="sigmoid"),
])
model.compile(...)
model.fit(X, y)
model.predict(X_new)
```

That is pretty much all the code needed to train and run inference on a neural network in TensorFlow.

## Know what is under the hood

Five lines of code building a state-of-the-art network can make you wonder what you actually did. Using cutting-edge libraries efficiently is a real skill to take away from this specialization — but you should also know what the code is doing underneath. Most ML engineers do not implement forward propagation by hand often; they use TensorFlow or PyTorch. Still, understanding the internals helps you debug when something goes wrong, runs slowly, or gives strange results — and things often do not work the first time.

So the next videos implement forward propagation from scratch in Python/NumPy.

## Try it yourself

1. What does `Sequential` do, and how does the code style differ from the explicit layer-by-layer version?
2. Which call trains the model, and which call runs inference on a new example?

## Links

- Previous: [[09 - Data in TensorFlow]]
- Next: [[11 - Forward prop in a single layer]]
