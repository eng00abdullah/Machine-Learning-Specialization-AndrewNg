# Additional Layer Types

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 12 of 15 (6 min) — Arabic version: [[12 - Additional Layer Types - عربي]]

## Beyond dense layers: convolutional layers

Every layer so far is **dense**: each unit sees all activations from the previous layer. Dense-only networks are already powerful, but other layer types exist. The example here is the **convolutional layer**: each unit looks at only a limited window of the input.

- Image version: one unit sees a small rectangle of pixels, the next unit a different rectangle, and so on, instead of every unit seeing the whole image.
- Benefits: faster computation, and often less training data needed / less prone to overfitting. (Popularized by Yann LeCun.)

EKG example (1D version): a heartbeat signal as 100 numbers $x_1,\dots,x_{100}$; classify heart disease or not. First convolutional layer, 9 units, each seeing a window of 20: unit 1 sees $x_1$–$x_{20}$, unit 2 sees $x_{11}$–$x_{30}$, unit 3 sees $x_{21}$–$x_{40}$, ..., last sees $x_{81}$–$x_{100}$. Second convolutional layer: 3 units, each seeing 5 of the 9 activations ($a_1$–$a_5$, $a_3$–$a_7$, $a_5$–$a_9$). Then a sigmoid output unit seeing all three.

The chart below shows the sliding windows of the first EKG convolutional layer.

![](../Charts/chart-conv-windows.png)

Architecture choices multiply: window size, number of units per layer. Multiple convolutional layers = a convolutional neural network (CNN). Much current research is inventing new layer types (transformers, LSTMs, attention) and plugging them together as building blocks. None of this is needed for this course's homework — it is intuition for what networks can be.

## Try it yourself

1. What makes a layer convolutional rather than dense?
2. In the EKG example, how many inputs does each first-layer unit see, and how far does the window slide?

## Links

- Previous: [[11 - Advanced Optimization]]
- Next: [[13 - What is a derivative]]
