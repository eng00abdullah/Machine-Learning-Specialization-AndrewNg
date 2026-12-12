# Gradient Descent Implementation

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 6 of 8 (8 min) — Arabic version: [[06 - Gradient Descent Implementation - عربي]]

## Same update rule, new derivatives

Goal: find $\vec{w}, b$ minimizing the logistic cost $J(\vec{w}, b)$, then use the model on new patients. Gradient descent updates each parameter as before, with simultaneous updates (compute all right-hand sides from the old values, then overwrite):

$$w_j := w_j - \alpha \frac{\partial}{\partial w_j} J(\vec{w}, b), \qquad b := b - \alpha \frac{\partial}{\partial b} J(\vec{w}, b)$$

Applying calculus to the cost from last video gives the derivatives:

$$\frac{\partial}{\partial w_j} J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}, \qquad \frac{\partial}{\partial b} J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

where $x_j^{(i)}$ is feature $j$ of training example $i$.

## Wait — identical to linear regression?

The update equations look exactly like gradient descent for linear regression. The difference is hidden inside $f$: in linear regression $f(\vec{x}) = \vec{w} \cdot \vec{x} + b$, while here $f(\vec{x}) = g(\vec{w} \cdot \vec{x} + b)$ with the sigmoid. Same-looking updates, very different algorithm.

## Practical points carried over

- **Monitoring convergence**: same as linear regression — plot $J$ against iterations and check it keeps decreasing and levels off.
- **Vectorization**: updating parameters one at a time works, but the vectorized implementation (as with linear regression) runs much faster. The optional labs show the code.
- **Feature scaling**: scaling features to similar ranges (say $-1$ to $+1$) speeds up gradient descent for logistic regression just as it did for linear regression.
- **scikit-learn**: a short optional lab shows training logistic regression with the scikit-learn library, which many practitioners use daily. Our `week03_code.py` does both: gradient descent from scratch, then scikit-learn on the same data. On that data gradient descent (1000 iterations) reached $J \approx 0.059$ and 96% training accuracy; scikit-learn reached 97% — it simply optimizes further.

## Try it yourself

1. Write the gradient descent update for $w_1$ in full, and point out exactly where the sigmoid hides.
2. Why does feature scaling help here for the same reason it helped linear regression?

## Links

- Previous: [[05 - Simplified Cost Function for Logistic Regression]]
- Next: [[07 - Regularized logistic regression]]
