# Linear regression model part 2

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 10 of 20 (6 min) — Arabic version: [[10 - Linear regression model part 2 - عربي]]

## How supervised learning works

Feed the training set (input features $x$ and output targets $y$) to the learning algorithm. It produces a function $f$ — historically called the hypothesis, here just called the **model**. Given a new input $x$, $f$ outputs a prediction:

$$\hat{y} = f(x)$$

$\hat{y}$ (y-hat) is the estimate; plain $y$ is the true target value in the training set. They may or may not be equal — for the client's house, the true price is unknown until it sells.

## Representing f as a straight line

$$f_{w,b}(x) = wx + b$$

$w$ and $b$ are numbers; their values determine the prediction. The subscript just says $f$ depends on $w$ and $b$; often it is dropped and written simply $f(x) = wx + b$.

Why a line and not a curve? A line is simple and easy to work with, and it is the foundation for the more complex non-linear models later.

This model is **linear regression with one variable** — one input feature $x$ (house size). The fancy name is **univariate linear regression** (uni = one, variate = variable). Later comes the version with many features: bedrooms, bathrooms, and so on.

## The key next step

To make this work you need a **cost function**: a way to measure how well the model is doing so you can improve it. That is the next video, and the idea is one of the most universal in ML — it is used in linear regression and in training the most advanced AI models.

## Try it yourself

1. What is the difference between $y$ and $\hat{y}$?
2. What do $w$ and $b$ control in $f_{w,b}(x) = wx + b$?

## Links

- Previous: [[09 - Linear regression model part 1]]
- Next: [[11 - Cost function formula]]
