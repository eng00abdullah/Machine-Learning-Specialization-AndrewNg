# Anomaly detection vs supervised learning

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 12 of 13 (9 min) — Arabic version: [[12 - Anomaly detection vs supervised learning - عربي]]

## The key difference

**Anomaly detection** fits when you have very few positive examples — 0 to 20 is not uncommon — and a large number of negative examples to build the model $p(x)$ from. The parameters of $p(x)$ are learned only from the negative (normal) examples; the few positives are used just for cross-validation and test evaluation.

**Supervised learning** fits when you have larger numbers of both positive and negative examples.

The deeper difference is what each assumes about future positives:

- Anomaly detection assumes there may be many different types of anomalies, including brand new ones never seen before. It models what normal looks like and flags anything that deviates a lot, so a completely new kind of failure still gets caught. With only, say, 20 positive examples, they cannot cover all the ways an aircraft engine could go wrong.
- Supervised learning assumes future positive examples will look similar to the positive examples in the training set, and learns what positives look like.

## Examples

| Application | Approach | Why |
|---|---|---|
| Financial fraud | Anomaly detection | New forms of fraud keep appearing; flag anything unlike past transactions. (Supervised learning is also used for previously seen fraud.) |
| Email spam | Supervised learning | Spam keeps trying to sell similar things; future spam resembles past spam. |
| Manufacturing, new defects | Anomaly detection | Catch brand new ways for a product to fail. |
| Manufacturing, known defects (e.g. scratched smartphone covers) | Supervised learning | The same defect repeats, and you can collect many labeled examples of it. |
| Hacked machines in a data center | Anomaly detection | Hackers find brand new ways in; many security applications work this way. |
| Weather prediction | Supervised learning | Only a handful of outcomes (sunny, rainy, snow) repeat over and over. |
| Diagnosing a known disease from symptoms | Supervised learning | The disease has been seen before, with labeled examples. |

So the rule of thumb: anomaly detection tries to find brand new positives that may look like nothing seen before, while supervised learning decides whether a new example resembles the positives it has already seen.

Next, practical tips on choosing features, which matters a lot for anomaly detection.

## Try it yourself

1. You have 15 examples of a rare machine failure and 50,000 normal examples, and failures can happen in new ways. Anomaly detection or supervised learning? Why?
2. Why does supervised learning work well for spam but less well for brand new fraud?

## Links

- Previous: [[11 - Developing and evaluating an anomaly detection system]]
- Next: [[13 - Choosing what features to use]]
