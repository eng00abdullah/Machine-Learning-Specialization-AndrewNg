# Deciding what to try next revisited

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 8 of 17 (9 min) — Arabic version: [[08 - Deciding what to try next revisited - عربي]]

## Back to the housing example

Earlier we had regularized linear regression predicting housing prices, making unacceptably large errors, with six ideas for what to try next. Now we can sort them: three of the six fix high bias, the other three fix high variance. That is why checking $J_{train}$ and $J_{cv}$ first matters — it tells you which half of the list is worth your time.

## Which fix goes where

| Idea | Fixes | Why |
|---|---|---|
| Get more training examples | High variance | More data does little for high bias, but helps a lot if you are overfitting a small training set |
| Try a smaller set of features | High variance | Fewer, less redundant features mean less flexibility to overfit |
| Get additional features | High bias | Size alone cannot predict price; bedrooms, floors and age give the model information it was missing |
| Add polynomial features | High bias | A straight line cannot fit the training set; $x^2, x^3, \dots$ let it fit better |
| Decrease $\lambda$ | High bias | Less weight on regularization, more on fitting the training set |
| Increase $\lambda$ | High variance | Forces a smoother, less wiggly fit that generalizes better |

The pattern: high variance means simplify the model (fewer features, larger $\lambda$) or get more data. High bias means the model is not even doing well on the training set, so make it more powerful (more features, polynomial features, smaller $\lambda$).

One warning: do not try to fix high bias by shrinking the training set. That makes the training error look better but worsens the cross-validation error and the actual performance. Never throw away training examples for that.

Bias and variance takes a short time to learn but, as one of Andrew's former PhD students put it, a lifetime to master. The practical habit is simple though: whenever you train a model, first decide whether it has high bias or high variance, then pick your next step from the matching half of the list.

## Try it yourself

1. Your housing model has $J_{train}$ close to human-level error but $J_{cv}$ much higher. Which three ideas from the table are worth trying?
2. A teammate suggests decreasing $\lambda$ and adding polynomial features to fix overfitting. What is wrong with that plan?

## Links

- Previous: [[07 - Learning curves]]
- Next: [[09 - Bias variance and neural networks]]
