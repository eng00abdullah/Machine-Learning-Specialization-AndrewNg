# The problem of overfitting

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 11 of 14 (10 min) — Arabic version: [[11 - The problem of overfitting - عربي]]

## Underfit, just right, overfit

Housing prices flatten as size increases. Three models on the same data:

- **Linear** ($x$ only): straight line, misses the flattening pattern. It does not even fit the training data well. This is **underfitting**, also called **high bias**. The algorithm has a strong preconception (bias) that price is a linear function of size, despite data to the contrary. Note: this technical "bias" is different from bias against ethnicities or genders, which also matters but is a separate meaning.
- **Quadratic** ($x$, $x^2$): curve fits pretty well, not perfectly. It would probably predict a new house well. Doing well on examples not in the training set is called **generalization**, and this model generalizes well. Call it **just right**.
- **4th-order polynomial** ($x$, $x^2$, $x^3$, $x^4$) on 5 training examples: the curve passes through all five points exactly, cost $J = 0$. But it is very wiggly, going up and down, even predicting some bigger houses cheaper than smaller ones. This is **overfitting**, also called **high variance**: it fits the training set almost too well and will not generalize. High variance because if the training set were slightly different, the fitted function could end up totally different, so predictions vary a lot.

The three cases side by side:

![](../Charts/chart-overfitting.png)

Goldilocks version: too cold (underfit), too hot (overfit), just right in the middle. The goal is a model with neither high bias nor high variance. Too many features tends to overfit; too few tends to underfit.

## Same story in classification

Tumor size $x_1$ and age $x_2$, benign circles versus malignant crosses, logistic regression decision boundary ($z = 0$):

- Plain linear $z$: straight-line boundary, okay but not great. Underfit, high bias.
- Add quadratic terms: boundary becomes ellipse-like, classifies most points right, a few crosses among the circles. Just right, generalizes well.
- Very high-order polynomial: boundary twists itself to fit every training point perfectly. Overfit, high variance, will not generalize to new patients.

The three decision boundaries:

![](../Charts/chart-classification-overfit.png)

## Try it yourself

1. A model gets $J = 0$ on the training set. Is that automatically good? Why or why not?
2. Match the terms: underfit, overfit, high bias, high variance. Which pairs mean almost the same thing?

## Links

- Previous: [[10 - Polynomial regression]]
- Next: [[12 - Addressing overfitting]]
