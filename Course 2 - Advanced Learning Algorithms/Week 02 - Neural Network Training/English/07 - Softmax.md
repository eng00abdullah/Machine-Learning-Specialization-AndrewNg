# Softmax

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 7 of 15 (7 min) — Arabic version: [[07 - Softmax - عربي]]

## From logistic to softmax

Logistic regression computes $z = \vec{w}\cdot\vec{x}+b$, then $a_1 = g(z) = P(y=1)$. Think of it as computing two numbers: $a_1 = P(y=1)$ and $a_2 = 1-a_1 = P(y=0)$, summing to 1. (Quiz: $P(y=1)=0.71 \Rightarrow P(y=0)=0.29$.)

Softmax regression generalizes this to $y \in \{1,\dots,N\}$. Each class gets its own parameters:

$$z_j = \vec{w}_j\cdot\vec{x} + b_j, \qquad a_j = \frac{e^{z_j}}{\sum_{k=1}^{N} e^{z_k}} = P(y=j \mid \vec{x})$$

By construction $a_1+\dots+a_N = 1$. (Quiz: $a_1=0.30, a_2=0.20, a_3=0.15 \Rightarrow a_4=0.35$.) With $N=2$, softmax reduces to logistic regression.

The chart below shows softmax turning raw scores $z$ into probabilities that sum to 1.

![](../Charts/chart-softmax.png)

## Loss

Rewrite the logistic loss as: loss $= -\log a_1$ if $y=1$, $-\log a_2$ if $y=0$. Softmax keeps the same idea:

$$\text{loss} = -\log a_y$$

Only the true class's probability enters. $-\log a_y$ is near 0 when $a_y\approx 1$ and grows steeply as $a_y$ shrinks, so training pushes the true class's probability up. Cost $J$ is the average loss over the training set, as always.

## Try it yourself

1. Compute softmax of $z=[2,1,0]$ roughly. Which class wins?
2. If $y=3$ and $a_3=0.5$, what is the loss? What if $a_3=0.1$?

## Links

- Previous: [[06 - Multiclass]]
- Next: [[08 - Neural Network with Softmax output]]
