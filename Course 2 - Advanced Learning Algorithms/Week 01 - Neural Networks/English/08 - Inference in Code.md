# Inference in Code

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 8 of 17 (8 min) — Arabic version: [[08 - Inference in Code - عربي]]

## TensorFlow and the coffee example

**TensorFlow** is one of the leading deep learning frameworks (the other popular one is PyTorch; this specialization uses TensorFlow). The running example switches to coffee roasting: you control the roasting **temperature** and **duration**, and the label is whether the coffee tastes good ($y = 1$) or bad ($y = 0$).

The intuition: too low a temperature or too short a duration → undercooked; too long or too hot → overcooked/burnt. Only settings inside a small triangle region give good coffee. (Simplified, but there have been serious ML projects on coffee roasting.)

This chart shows the good-coffee triangle and the example setting, 200°C for 17 minutes.

![](../Charts/chart-coffee.png)

## Inference code, layer by layer

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

x = np.array([[200.0, 17.0]])          # temperature, duration
layer_1 = Dense(units=3, activation="sigmoid")
a1 = layer_1(x)                        # 3 numbers, e.g. [0.2, 0.7, 0.3]
layer_2 = Dense(units=1, activation="sigmoid")
a2 = layer_2(a1)                       # 1 number, e.g. 0.8
yhat = 1 if a2 >= 0.5 else 0
```

Key points:

- **`Dense`** is the name for the layer type you have learned so far: every unit connects to every input of the previous layer. (Other layer types come later.)
- A layer object is a **function**: `layer_1(x)` applies the layer to the input and returns the activations. `units=3` means three hidden units; `activation="sigmoid"` is the activation function $g$.
- `a1` has three numbers because layer 1 has three units; `a2` is one number. Threshold at 0.5 if you want a binary prediction.
- Details like importing TensorFlow and loading the parameters $W, b$ are covered in the lab.

## Same pattern for digits

The digit network from the last video is identical in structure, just bigger layers:

```python
x = np.array([[ ... 64 pixel values ... ]])
layer_1 = Dense(units=25, activation="sigmoid")
a1 = layer_1(x)
layer_2 = Dense(units=15, activation="sigmoid")
a2 = layer_2(a1)
layer_3 = Dense(units=1, activation="sigmoid")
a3 = layer_3(a2)
yhat = 1 if a3 >= 0.5 else 0
```

One thing to get right is the structure of the NumPy arrays you feed in — note the double square brackets in `x`. That is the next video.

## Try it yourself

1. In the coffee code, why does `a1` contain three numbers and `a2` only one?
2. What does `Dense` mean, and what is `layer_1` in the code — data or a function?

## Links

- Previous: [[07 - Inference making predictions (forward propagation)]]
- Next: [[09 - Data in TensorFlow]]
