# TensorFlow implementation

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 1 of 15 (10 min) — Arabic version: [[01 - TensorFlow implementation - عربي]]

## The three steps

Last week was inference with an already-trained network. This week is training: learning the parameters from your own labeled data. The running example is still handwritten digits, 0 versus 1, with 25 units in the first hidden layer, 15 in the second, and 1 output unit.

Training in TensorFlow is three steps:

```python
model = Sequential([
    Dense(units=25, activation="sigmoid"),
    Dense(units=15, activation="sigmoid"),
    Dense(units=1,  activation="sigmoid"),
])
model.compile(loss=BinaryCrossentropy())
model.fit(X, y, epochs=100)
```

1. **Specify the model.** `Sequential` strings the layers together; this defines how the output is computed from the input (forward propagation).
2. **Compile with a loss.** The key choice in `compile` is the loss function — here **binary crossentropy**, explained next video.
3. **Fit.** `model.fit(X, y)` trains the model from step 1, using the loss from step 2, on the dataset. `epochs` is how many steps (passes) of the learning algorithm to run — the same choice as "how many gradient descent steps" in Course 1.

That is genuinely all the code. The rest of the week is about understanding what these lines do, because when training misbehaves, the mental model is what lets you debug it instead of guessing.

## Try it yourself

1. What does each of the three steps specify?
2. What does `epochs=100` mean?

## Links

- Next: [[02 - Training Details]]
