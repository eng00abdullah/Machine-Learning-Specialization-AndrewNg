# Feature engineering

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 9 of 14 (8 min) — Arabic version: [[09 - Feature engineering - عربي]]

## Designing features instead of just taking them

The choice of features can have a huge impact on performance. For many practical applications, choosing or engineering the right features is a critical step.

Example: predicting house price from the lot. $x_1$ = frontage (width of the lot), $x_2$ = depth of the lot. The plain model:

$$f_{\vec{w},b}(\vec{x}) = w_1 x_1 + w_2 x_2 + b$$

But your intuition says the **area** of the land probably predicts price better than width and depth separately. So define a new feature:

$$x_3 = x_1 \times x_2 \quad \text{(area of the lot)}$$

and use $f_{\vec{w},b}(\vec{x}) = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$. Now the algorithm can learn from the data whether frontage, depth, or area matters most.

This is **feature engineering**: using your knowledge or intuition about the problem to design new features, usually by transforming or combining the original features, to make it easier for the algorithm to make accurate predictions. You are not stuck with the features you happened to start with.

One flavor of feature engineering lets you fit curves, not just straight lines. That is the next video.

## Try it yourself

1. You have house width and depth. Why might $x_3 = x_1 x_2$ help more than just using $x_1$ and $x_2$?
2. In your own words, what is feature engineering?

## Links

- Previous: [[08 - Choosing the learning rate]]
- Next: [[10 - Polynomial regression]]
