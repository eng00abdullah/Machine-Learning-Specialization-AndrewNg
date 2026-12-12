# Logistic regression

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 2 of 8 (10 min) — Arabic version: [[02 - Logistic regression - عربي]]

## The S-shaped curve

Logistic regression is probably the single most widely used classification algorithm in the world. Instead of a straight line, it fits an **S-shaped curve** to the tumor data. For a patient with a given tumor size, the curve might output 0.7 — closer to malignant than benign. The label $y$ itself is never 0.7; it is only ever 0 or 1. What 0.7 means comes below.

This is the fitted S-curve on tumor-size style data, with a patient where the model outputs 0.7 marked:

![](../Charts/chart-tumor-scurve.png)

## The sigmoid function

The building block is the **sigmoid function**, also called the logistic function:

$$g(z) = \frac{1}{1 + e^{-z}}$$

where $e \approx 2.7$ is the mathematical constant. Its behavior:

- $z$ large (say 100): $e^{-z}$ is tiny, so $g(z) \approx \frac{1}{1 + \text{tiny}} \approx 1$.
- $z$ very negative: $e^{-z}$ is huge, so $g(z) \approx 0$.
- $z = 0$: $e^{0} = 1$, so $g(0) = \frac{1}{1+1} = 0.5$. The curve crosses the vertical axis at 0.5.

So $g(z)$ always lands between 0 and 1. Here is its shape:

![](../Charts/chart-sigmoid.png)

## Building the model in two steps

1. Compute the familiar linear part and store it in $z$: $z = \vec{w} \cdot \vec{x} + b$.
2. Pass $z$ through the sigmoid: $f_{\vec{w},b}(\vec{x}) = g(z) = g(\vec{w} \cdot \vec{x} + b) = \dfrac{1}{1 + e^{-(\vec{w} \cdot \vec{x} + b)}}$.

That is the logistic regression model: features in, a number between 0 and 1 out.

## Interpreting the output as a probability

Read $f(\vec{x})$ as the **probability that $y = 1$** given the input $\vec{x}$. Output 0.7 means the model thinks there is a 70% chance the tumor is malignant. Since $y$ must be 0 or 1, the probabilities add to 1: 70% chance of $y = 1$ means 30% chance of $y = 0$.

In papers you may see this written $f(\vec{x}) = P(y = 1 \mid \vec{x}; \vec{w}, b)$ — the semicolon just says $\vec{w}$ and $b$ are parameters of the computation. You do not need that notation for this course.

Real-world note from Ng: for a long time, a lot of internet advertising was driven by a slight variation of logistic regression — it decided which ad you saw on large websites, and it was very lucrative.

## Try it yourself

1. Compute $g(2)$ and $g(-2)$ by hand (use $e \approx 2.718$). What do the two values add up to?
2. A model outputs $f(\vec{x}) = 0.3$ for a transaction being fraudulent. What is the probability it is not fraudulent, in the model's view?

## Links

- Previous: [[01 - Motivations]]
- Next: [[03 - Decision boundary]]
