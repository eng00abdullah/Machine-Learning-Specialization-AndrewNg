# Iterative loop of ML development

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 10 of 17 (6 min) — Arabic version: [[10 - Iterative loop of ML development - عربي]]

## The loop

Building an ML system is iterative. First you choose the architecture: the model, the data, the hyperparameters. Then you implement and train — and the first model almost never works as well as you want. Next you run diagnostics, like checking bias and variance, and error analysis (next video). Based on what the diagnostics say, you decide what to change: a bigger network, a different $\lambda$, more data, more or fewer features. Then you go around the loop again. It usually takes several rounds to reach the performance you want.

The chart below shows the loop: architecture, train, diagnostics, decisions, and back to the start.

![](../Charts/chart-iterative-loop.png)

## Example: a spam classifier

Spam emails often deliberately misspell words (watches, medicine, mortgages) to trip up filters, while a normal email is just, say, your brother writing about getting together for Christmas. This is text classification: input features from the email, output $y = 1$ for spam, $0$ for non-spam.

One way to build features: take the top 10,000 words in the dictionary and set $x_1, \dots, x_{10000}$ to 1 or 0 depending on whether each word appears. (Counting occurrences instead also works, but 0/1 already does decently.) Then train logistic regression or a neural network on those features.

## Too many ideas, so diagnose first

Once the first model is trained, improvement ideas pile up:

- Collect more data, e.g. honeypot projects: fake email addresses planted so spammers send to them, giving you labeled spam for free.
- Sophisticated features from email routing — the header information about which servers the email passed through can hint that it came from a spammer.
- Better body features: treat "discount" and "discounting" as the same word.
- Algorithms to detect deliberate misspellings.

Choosing the promising direction can speed a project up easily 10 times compared to picking a weak one. Diagnostics are how you choose: if the model has high bias, months on a honeypot project will not help much; if it has high variance, more data could help a lot. Bias/variance is one diagnostic; error analysis is the other big one.

## Try it yourself

1. In the spam example, which diagnostic result would make the honeypot project the right next step?
2. Why is "train once, ship it" not how ML development usually goes?

## Links

- Previous: [[09 - Bias variance and neural networks]]
- Next: [[11 - Error analysis]]
