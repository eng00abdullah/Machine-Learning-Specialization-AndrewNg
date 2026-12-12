# Alternatives to the sigmoid activation

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 3 of 15 (6 min) — Arabic version: [[03 - Alternatives to the sigmoid activation - عربي]]

## Why swap the activation?

Sigmoid forces every activation into $[0,1]$. In the demand example, "awareness" is not really binary — people can be a little aware, very aware, or it can go viral. A quantity like that wants to be any non-negative number, not capped at 1. Swapping the activation function $g$ is how you allow that.

The three common choices:

$$g(z) = \frac{1}{1+e^{-z}} \quad\text{(sigmoid)}, \qquad g(z) = \max(0, z) \quad\text{(ReLU)}, \qquad g(z) = z \quad\text{(linear)}$$

The chart below shows the three functions side by side.

![](../Charts/chart-activations.png)

- **ReLU** (rectified linear unit): 0 for $z<0$, then the 45-degree line $g(z)=z$ for $z\ge 0$. Activations can be any non-negative value.
- **Linear**: $g(z)=z$, so $a = \vec{w}\cdot\vec{x}+b$ with nothing applied. People sometimes call this "no activation function"; in this course it is called the linear activation.
- **Sigmoid**: the Course 1 logistic function, output in $(0,1)$.

A fourth, **softmax**, comes later this week for multiclass output layers. Next video: how to choose among these.

## Try it yourself

1. Why is sigmoid a bad fit for the "awareness" unit?
2. What values can a ReLU activation take? A linear one?

## Links

- Previous: [[02 - Training Details]]
- Next: [[04 - Choosing activation functions]]
