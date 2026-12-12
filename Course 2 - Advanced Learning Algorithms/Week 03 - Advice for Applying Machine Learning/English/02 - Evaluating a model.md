# 02 - Evaluating a model

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 2 of 17 (8 min) — Arabic version: [[02 - Evaluating a model - عربي]]

## Why plotting is not enough

Fit a 4th-order polynomial (features $x, x^2, x^3, x^4$) to 5 house-price points and it can pass almost exactly through the training data, yet the wiggly curve will generalize badly to new houses. With one feature you can plot $f$ and see the problem. But with features like size, bedrooms, floors and age ($x_1$ to $x_4$), you cannot plot a four-dimensional function. We need a systematic way to evaluate a model.

## Train/test split

Split the data instead of training on all of it: about 70% training set, 30% test set (80/20 is also common). With 10 examples that is 7 training and 3 test. Notation: training examples $(x^{(1)},y^{(1)}),\dots,(x^{(m_{train})},y^{(m_{train})})$, and test examples $(x^{(1)}_{test},y^{(1)}_{test}),\dots,(x^{(m_{test})}_{test},y^{(m_{test})}_{test})$.

Train by minimizing the usual cost, squared error plus regularization:

$$J(\vec{w},b)=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}\big(f_{\vec{w},b}(x^{(i)})-y^{(i)}\big)^2+\frac{\lambda}{2m_{train}}\sum_j w_j^2$$

Then measure errors without the regularization term:

$$J_{test}(\vec{w},b)=\frac{1}{2m_{test}}\sum_{i=1}^{m_{test}}\big(f_{\vec{w},b}(x^{(i)}_{test})-y^{(i)}_{test}\big)^2$$

$$J_{train}(\vec{w},b)=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}\big(f_{\vec{w},b}(x^{(i)})-y^{(i)}\big)^2$$

For the wiggly polynomial, $J_{train}\approx 0$ but $J_{test}$ is high: it memorized the training houses and does badly on houses it has not seen. That gap is exactly what the test set reveals.

The chart below shows how a model can fit the training points well while missing test points by a lot.

![](../Charts/chart-model-evaluation.png)

## Classification

Same idea. For logistic regression (e.g. handwritten digits 0 vs 1), $J_{test}$ and $J_{train}$ can be the average logistic loss on each set. But a more common definition in classification is simply the fraction misclassified. Predict $\hat{y}=1$ if $f(x)\ge 0.5$, else $\hat{y}=0$, then:

$$J_{test}=\text{fraction of test set where }\hat{y}\ne y, \qquad J_{train}=\text{fraction of training set where }\hat{y}\ne y$$

So for digits, $J_{test}$ is the fraction of test digits where a 0 was called 1 or a 1 was called 0.

This split gives an honest measure of performance, and with one refinement (next video) it lets an algorithm automatically choose between models, like a straight line vs a 2nd, 3rd or 4th order polynomial.

## Try it yourself

1. You have 100 examples and use a 70/30 split. What are $m_{train}$ and $m_{test}$? If 6 test examples are misclassified, what is $J_{test}$ as a fraction?
2. A model has $J_{train}\approx 0$ and a large $J_{test}$. In plain words, what went wrong?

## Links

- Previous: [[01 - Deciding what to try next]]
- Next: [[03 - Model selection and training cross validation test sets]]
