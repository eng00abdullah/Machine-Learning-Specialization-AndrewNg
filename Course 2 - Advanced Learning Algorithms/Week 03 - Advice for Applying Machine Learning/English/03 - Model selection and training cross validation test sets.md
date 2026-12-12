# 03 - Model selection and training cross validation test sets

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 3 of 17 (9 min) — Arabic version: [[03 - Model selection and training cross validation test sets - عربي]]

## The flawed way to choose a model

Training error is not a good estimate of generalization error (error on new examples), because $\vec{w},b$ were fit to the training set. $J_{test}$ is better, since the model never trained on it. So why not choose the polynomial degree $d$ with the lowest $J_{test}$? Try $d=1,2,\dots,10$, get parameters $\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}$ up to $\vec{w}^{\langle 10\rangle},b^{\langle 10\rangle}$, and say $d=5$ gives the lowest $J_{test}$.

The problem: you just fit one extra parameter, $d$, using the test set. So $J_{test}(\vec{w}^{\langle 5\rangle},b^{\langle 5\rangle})$ is now an optimistic estimate, likely lower than the true generalization error, just like training error was optimistic after fitting $\vec{w},b$ on the training set. Do not do it this way.

## Three sets: train, cross-validation, test

Split the data three ways instead. With 10 examples: 60% training ($m_{train}=6$), 20% cross-validation ($m_{cv}=2$), 20% test ($m_{test}=2$). Cross-validation examples are $(x^{(1)}_{cv},y^{(1)}_{cv}),\dots,(x^{(m_{cv})}_{cv},y^{(m_{cv})}_{cv})$. The cross-validation set is also called the validation set, development set, or dev set for short. Same thing.

Three errors, none of them including the regularization term:

$$J_{train}(\vec{w},b)=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}\big(f_{\vec{w},b}(x^{(i)})-y^{(i)}\big)^2$$

$$J_{cv}(\vec{w},b)=\frac{1}{2m_{cv}}\sum_{i=1}^{m_{cv}}\big(f_{\vec{w},b}(x^{(i)}_{cv})-y^{(i)}_{cv}\big)^2$$

$$J_{test}(\vec{w},b)=\frac{1}{2m_{test}}\sum_{i=1}^{m_{test}}\big(f_{\vec{w},b}(x^{(i)}_{test})-y^{(i)}_{test}\big)^2$$

$J_{cv}$ is also called validation error or dev error. For classification, all three are usually the fraction misclassified.

## Model selection procedure

1. Fit each candidate on the training set only: $d=1,\dots,10$ gives $\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}$ up to $\vec{w}^{\langle 10\rangle},b^{\langle 10\rangle}$.
2. Evaluate each on the cross-validation set: $J_{cv}(\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}),\dots,J_{cv}(\vec{w}^{\langle 10\rangle},b^{\langle 10\rangle})$.
3. Pick the model with the lowest $J_{cv}$. Say that is $d=4$, so use $\vec{w}^{\langle 4\rangle},b^{\langle 4\rangle}$.
4. Only now touch the test set, and report $J_{test}(\vec{w}^{\langle 4\rangle},b^{\langle 4\rangle})$ as the estimate of generalization error.

This is fair because nothing, neither $\vec{w},b$ nor $d$, was fit to the test set.

The chart below shows the three-way split and which set is used for fitting, choosing, and final reporting.

![](../Charts/chart-model-selection.png)

The same procedure chooses a neural network architecture. Train three networks for digit recognition (small, medium, larger), compute $J_{cv}$ as the fraction of cross-validation examples misclassified, pick the lowest (say the second network), then estimate generalization error on the test set.

Best practice: make all decisions using only the training and cross-validation sets. Do not look at the test set while still deciding. Evaluate on it once, at the end, with the final model.

## Try it yourself

1. You try $d=1$ to $d=10$ and $d=5$ has the lowest $J_{test}$, so you report that $J_{test}$ as your expected error on new data. Why is that number probably too optimistic?
2. With 1000 examples split 60/20/20, how many examples go in each set, and which set decides between three neural network sizes?

## Links

- Previous: [[02 - Evaluating a model]]
- Next: [[04 - Diagnosing bias and variance]]
