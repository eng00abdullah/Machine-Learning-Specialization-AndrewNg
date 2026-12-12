# 01 - Deciding what to try next

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 1 of 17 (9 min) — Arabic version: [[01 - Deciding what to try next - عربي]]

## The real skill: choosing the next step

By now we have many tools: linear regression, logistic regression, neural networks, and decision trees coming next week. Knowing the algorithms is not enough. A skilled team might build a system in a couple of weeks that takes another team six months, mostly because of the decisions they make along the way about what to try next.

Say regularized linear regression for house prices makes unacceptably large errors. The list of things you could try is long:

- Get more training examples.
- Use fewer features, if there seem to be too many.
- Get additional features, e.g. more properties of the houses.
- Add polynomial features like $x_1^2$, $x_2^2$, $x_1x_2$.
- Decrease $\lambda$, if it might be too big.
- Increase $\lambda$, if it might be too small.

On any given application, some of these will help and some will not. The key is knowing where to invest your time. Teams have spent many months collecting more training data, and sometimes that helps a lot and sometimes it barely helps at all.

## Diagnostics

A diagnostic is a test you run to understand what is or is not working in your algorithm, so it can guide what to do next. For example, a diagnostic might tell you whether collecting more data is worth weeks or months of effort. If yes, you invest in it; if no, the diagnostic just saved you those months.

Diagnostics themselves take time to implement, but running them is usually a very good use of time. That is what this week is about. First step: a systematic way to evaluate how well a model is doing, which is the next video.

## Try it yourself

1. Your house-price model has large errors. Write down three different things you could try next, and for each one say what evidence would tell you it is worth trying.
2. Why can collecting more training data sometimes fail to improve a model, even after months of work?

## Links

- Next: [[02 - Evaluating a model]]
