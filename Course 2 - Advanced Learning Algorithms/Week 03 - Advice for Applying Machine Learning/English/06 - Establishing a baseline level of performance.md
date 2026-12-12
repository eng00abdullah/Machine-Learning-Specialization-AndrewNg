# 06 - Establishing a baseline level of performance

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 6 of 17 (6 min) — Arabic version: [[06 - Establishing a baseline level of performance - عربي]]

## A speech recognition example

People often search the web on their phones by speaking, e.g. "What is today's weather?" or "Coffee shops near me." Suppose a speech recognition system gets $J_{train}=10.8\%$ error (it transcribes 89.2% of training clips perfectly, with some mistake in the other 10.8%) and $J_{cv}=14.8\%$. Is 10.8% training error high? It sounds high, which would suggest high bias.

But measure human level performance: fluent speakers transcribing the same clips get 10.6% error. Why so high? Many clips are noisy, with parts nobody can make out. If humans make 10.6% error, expecting the algorithm to do much better is unrealistic.

So compare against that baseline. The gap between baseline and training error is only $10.8-10.6=0.2\%$: the model is nearly at human level on the training set, so bias is not really the problem. The gap between training and cross-validation error is $14.8-10.8=4.0\%$, much larger. This algorithm mainly has a variance problem.

## The two gaps

A baseline level of performance is the error you can reasonably hope to reach. Ways to establish it:

- Human level performance, especially for unstructured data like audio, images and text, where humans are very good.
- A competing or previous algorithm's performance, if you can measure it.
- A guess based on prior experience.

Sometimes the baseline is 0%, if perfect performance is the goal. For noisy speech it is much higher than 0.

Then judge with two gaps:

- Baseline to $J_{train}$ gap: if large, high bias problem.
- $J_{train}$ to $J_{cv}$ gap: if large, high variance problem.

The chart below shows these two gaps for the speech example, a small bias gap and a large variance gap.

![](../Charts/chart-baseline-gaps.png)

Second example: baseline-to-training gap of 4.4%, with $J_{cv}$ only a little above $J_{train}$. That is high bias: training error is far above what humans achieve, but cross-validation is barely worse.

And both can happen: a 4.4% baseline-to-training gap together with a 4.7% training-to-cv gap means high bias and high variance at once. Hopefully not often.

So instead of asking "is my training error large?", ask "is it large relative to the baseline I hope to reach, e.g. human performance?" And separately, "is $J_{cv}$ much larger than $J_{train}$?" Those two answers tell you where the problem is.

## Try it yourself

1. Baseline 10.6%, $J_{train}=10.8\%$, $J_{cv}=14.8\%$. Compute both gaps and say whether this is mainly bias or variance.
2. Another model has a baseline-to-training gap of 4.4% and a training-to-cv gap of 4.7%. What do you conclude?

## Links

- Previous: [[05 - Regularization and bias variance]]
- Next: [[07 - Learning curves]]
