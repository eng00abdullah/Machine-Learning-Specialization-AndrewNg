# Linear regression model part 1

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 9 of 20 (10 min) — Arabic version: [[09 - Linear regression model part 1 - عربي]]

## The first model: fit a straight line

Linear regression means fitting a straight line to your data. It is probably the most widely used learning algorithm in the world, and the concepts here carry over to almost every other model in the specialization.

The dataset: house sizes and prices from Portland. Horizontal axis: size in square feet. Vertical axis: price in thousands of dollars. Each cross is one house that was sold.

A client wants to sell her 1,250 square foot house. Fit a straight line to the data, go up from 1,250 to the line, then across to the price axis: about **$220,000**.

The data and the fitted line, with the 1,250 sq ft prediction marked:

![](../Charts/chart-house-fit.png)

This is supervised learning because the training data includes the right answers (the prices). It is regression because the output is a number. Classification, by contrast, has a small discrete set of outputs (cat vs dog, or one of 10 medical conditions).

## Notation (used all specialization)

| Symbol | Meaning |
|---|---|
| training set | the dataset used to train the model |
| $x$ | input variable, also called the feature / input feature |
| $y$ | output variable, also called the target variable |
| $m$ | number of training examples (here $m = 47$) |
| $(x, y)$ | a single training example |
| $(x^{(i)}, y^{(i)})$ | the $i$-th training example, row $i$ of the table |

First row of the table: a 2,104 square foot house sold for $400,000, so $x^{(1)} = 2104$ and $y^{(1)} = 400$ (price in thousands).

> [!tip]- Hint
> The superscript in $x^{(i)}$ is an index, not an exponent. $x^{(2)}$ is the second training example, not $x$ squared.

The client's house is not in the training set — it has not sold yet, so nobody knows its price. You train on the 47 sold houses, then predict hers.

## Try it yourself

1. In the Portland data, what are $x$, $y$, and $m$? What is $(x^{(1)}, y^{(1)})$?
2. Why is the client's house not part of the training set?

## Links

- Previous: [[08 - Jupyter Notebooks]]
- Next: [[10 - Linear regression model part 2]]
