# Learning curves

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 7 of 17 (9 min) — Arabic version: [[07 - Learning curves - عربي]]

## What a learning curve plots

A learning curve shows how the algorithm does as it gets more experience, meaning more training examples. The horizontal axis is $m_{train}$, the training set size, and the vertical axis is the error: both $J_{train}$ and $J_{cv}$.

Take a quadratic (second-order polynomial) fit. As $m_{train}$ grows, $J_{cv}$ goes down, which makes sense: more data, better model. But $J_{train}$ goes up. With 1 or 2 examples a curve fits them exactly, so training error is zero; even 3 examples are easy for a quadratic. At 4 or 5 examples it starts missing a little, and the more examples you add, the harder it is to fit every single one perfectly. So training error rises with training set size.

Also, $J_{cv}$ is normally above $J_{train}$, since the parameters were fit to the training set. With a tiny training set the gap can be large.

## High bias: both curves flatten

Now fit a straight line to data that really needs a curve — the high bias (underfitting) case. $J_{train}$ rises, then flattens out (plateaus). $J_{cv}$ comes down and also flattens, staying above $J_{train}$. The reason is simple: a straight line barely changes once you have enough examples, so extra data changes almost nothing.

If you also plot a baseline, like human-level performance, it sits well below both curves. That big gap between the baseline and $J_{train}$ is the sign of high bias: a more complex model could in principle do much better.

The key point: if you extend the plot far to the right, both curves just stay flat. They never drop down to the baseline. So if your algorithm has high bias, collecting more training data by itself will not help much. Check for high bias before spending a lot of effort collecting data.

## High variance: a big gap

Now the opposite: a fourth-order polynomial with small $\lambda$ (or $\lambda = 0$). It fits the training data very well but generalizes poorly. Here $J_{train}$ is low — it can even be below human-level performance, because overfitting can give an unrealistically low, even zero, training error — while $J_{cv}$ is much higher. That huge gap between $J_{cv}$ and $J_{train}$ is the sign of high variance.

Here more data does help. Extrapolating to the right, $J_{train}$ keeps rising a bit while $J_{cv}$ keeps coming down toward it, getting closer to human-level performance. With enough examples, the fourth-order fit stops being so wiggly.

The chart below puts the two cases side by side: flat curves far from the baseline for high bias, and a big $J_{cv}$–$J_{train}$ gap that closes with more data for high variance.

![](../Charts/chart-learning-curves.png)

## Plotting them in practice

You can plot learning curves yourself: with, say, 1,000 training examples, train on 100, then 200 (holding the rest out), and so on, recording $J_{train}$ and $J_{cv}$ each time. The shape tells you whether you look more like the high bias or the high variance picture. The downside is cost: training many models on different-sized subsets is computationally expensive, so in practice people do not plot them that often. Still, keeping the mental picture helps when deciding whether more data is worth collecting.

## Try it yourself

1. Your $J_{train}$ and $J_{cv}$ have both flattened, well above human-level error. Will doubling the training set fix it? What should you try instead?
2. Why does $J_{train}$ usually increase, not decrease, as $m_{train}$ grows?

## Links

- Previous: [[06 - Establishing a baseline level of performance]]
- Next: [[08 - Deciding what to try next revisited]]
