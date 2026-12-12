# Addressing overfitting

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 12 of 14 (10 min) — Arabic version: [[12 - Addressing overfitting - عربي]]

## Three ways to fight overfitting

**1. Collect more training data.** The number one tool against overfitting. With more examples, even a high-order polynomial learns a less wiggly function. But it is not always an option: maybe only so many houses have been sold in this location.

**2. Use fewer features (feature selection).** Drop some polynomial features, or, with 100 house features (size, bedrooms, floors, age, neighborhood income, distance to coffee shop, ...) and not enough data, keep only the most useful subset, say size, bedrooms, and age. Choosing the subset by intuition is one way; Course 2 shows algorithms that choose automatically. Downside: you throw away information, since maybe all 100 features are actually useful.

**3. Regularization.** Shrink the parameter values instead of deleting features. Setting a parameter to 0 is the same as eliminating its feature, which is harsh. Regularization is gentler: encourage the algorithm to keep $w_1, w_2, w_3, w_4$ small without forcing them to exactly 0. Even with a high-order polynomial, smaller parameters give a curve that fits much better. You keep all your features, but none of them has an overly large effect.

By convention, regularize $w_1$ through $w_n$ but not $b$. Whether you also regularize $b$ makes very little difference in practice.

Ng uses regularization all the time, including for neural networks later in the specialization. The next video makes it precise with a modified cost function.

## Try it yourself

1. You have 100 features and very little data, and you cannot get more data. What are your two remaining options, and what is the downside of one of them?
2. Why is regularization described as gentler than feature selection?

## Links

- Previous: [[11 - The problem of overfitting]]
- Next: [[13 - Cost function with regularization]]
