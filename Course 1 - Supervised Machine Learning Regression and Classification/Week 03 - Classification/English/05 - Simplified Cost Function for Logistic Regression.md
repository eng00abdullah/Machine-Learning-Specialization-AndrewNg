# Simplified Cost Function for Logistic Regression

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 5 of 8 (8 min) — Arabic version: [[05 - Simplified Cost Function for Logistic Regression - عربي]]

## One line instead of two cases

Last video's loss had two cases depending on $y$. Since $y$ is only ever 0 or 1, both cases collapse into a single expression:

$$L(f(\vec{x}), y) = -y \log(f(\vec{x})) - (1 - y) \log(1 - f(\vec{x}))$$

Check the equivalence:

- $y = 1$: the second term has $(1 - y) = 0$ and vanishes, leaving $-\log(f(\vec{x}))$. Same as before.
- $y = 0$: the first term has $y = 0$ and vanishes, leaving $-\log(1 - f(\vec{x}))$. Same as before.

One equation, no case split — simpler to implement.

## The cost function everyone uses

Cost is the average loss over the $m$ training examples. Substituting the simplified loss and pulling the minus sign out front:

$$J(\vec{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(f(\vec{x}^{(i)})\right) + \left(1 - y^{(i)}\right) \log\left(1 - f(\vec{x}^{(i)})\right) \right]$$

This is the cost function pretty much everyone uses to train logistic regression. Better-fitting decision boundaries give lower values of $J$; worse ones give higher.

## Where does this cost come from?

Briefly, from statistics: it is derived from **maximum likelihood estimation**, a principled way of finding parameters for a model. You do not need the details for this course — just know there is a deeper justification, and the practical payoff you already saw: this cost is convex, so gradient descent works reliably.

Now we are ready to apply gradient descent to it.

## Try it yourself

1. Using the simplified loss, compute the loss for $y = 1$, $f(\vec{x}) = 0.8$, and for $y = 0$, $f(\vec{x}) = 0.8$. Which is bigger, and does that make sense?
2. In the simplified loss, what kills the unwanted term in each case?

## Links

- Previous: [[04 - Cost function for logistic regression]]
- Next: [[06 - Gradient Descent Implementation]]
