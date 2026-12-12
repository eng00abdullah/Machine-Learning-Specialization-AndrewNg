# Polynomial regression

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 10 of 14 (7 min) — Arabic version: [[10 - Polynomial regression - عربي]]

## Fitting curves with engineered features

**Polynomial regression** = multiple linear regression where some features are powers of the original feature. It is still linear regression in the parameters; the curve comes from the features.

Housing data where price flattens as size grows. Options:

- Quadratic: features $x$ and $x^2$, model $f(x) = w_1 x + w_2 x^2 + b$. Fits better, but a quadratic eventually **comes back down**, and bigger houses should not get cheaper.
- Cubic: features $x$, $x^2$, $x^3$, model $f(x) = w_1 x + w_2 x^2 + w_3 x^3 + b$. The curve comes back up as size increases, which makes more sense.
- Square root: $f(x) = w_1 x + w_2 \sqrt{x} + b$. The square root flattens gradually and never comes back down. Also a reasonable choice.

Straight line, quadratic, and cubic fits on flattening housing data:

![](../Charts/chart-polynomial-fits.png)

## Feature scaling becomes critical

If size $x$ ranges 1 to 1,000 sq ft, then $x^2$ ranges 1 to 1,000,000 and $x^3$ ranges 1 to 1,000,000,000. These ranges are wildly different, so with gradient descent you must apply feature scaling to bring them into comparable ranges.

## Which features should you use?

You have a real choice here. Later, in Course 2, you will see a systematic process for comparing models with different features and measuring which performs better. For now, just know the choice exists, and that engineered features can give a much better model.

Side note: **scikit-learn** is the widely used open-source ML library used at many top AI companies; its linear regression takes a few lines of code. Still, learn to implement it yourself first so it is not a black box.

## Try it yourself

1. Why can a quadratic model be a bad choice for house prices even if it fits the training data well?
2. If $x$ ranges 1 to 1,000, what are the ranges of $x^2$ and $x^3$, and what must you do before gradient descent?

## Links

- Previous: [[09 - Feature engineering]]
- Next: [[11 - The problem of overfitting]]
