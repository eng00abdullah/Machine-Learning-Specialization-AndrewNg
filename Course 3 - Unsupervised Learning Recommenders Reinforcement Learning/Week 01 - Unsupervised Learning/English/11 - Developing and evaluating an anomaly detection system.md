# Developing and evaluating an anomaly detection system

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 11 of 13 (11 min) — Arabic version: [[11 - Developing and evaluating an anomaly detection system - عربي]]

## Real-number evaluation

When developing an algorithm — choosing features, tuning $\varepsilon$ — decisions are much easier if you can compute a single number that tells you whether a change made things better or worse. This is called **real-number evaluation**.

Anomaly detection is mostly unsupervised, but in practice we often have a small number of labeled examples: previously seen anomalies labeled $y = 1$, and normal examples labeled $y = 0$. The training set is still treated as all normal ($y = 0$); if a few anomalies slip into it, the algorithm usually still does okay. The labeled anomalies go into cross-validation and test sets so we can evaluate and tune.

## Example split: aircraft engines

Suppose we have 10,000 good engines and 20 known anomalous ones (having somewhere from 2 to 50 known anomalies is typical). One way to split:

- **Training:** 6,000 good engines. Fit the Gaussians $p(x)$ on these.
- **Cross-validation:** 2,000 good + 10 anomalous. Use this to tune $\varepsilon$ and the choice of features — checking how many of the 10 anomalies it flags without flagging too many of the 2,000 good ones.
- **Test:** 2,000 good + 10 anomalous. Evaluate the final system here.

The chart below shows this 6000 / 2000+10 / 2000+10 split of the good and anomalous engines.

![](../Charts/chart-eval-split.png)

It is still primarily unsupervised, since the model is learned from the (assumed normal) training set; the labeled anomalies are only for tuning and evaluation.

## Alternative: no test set

When anomalies are very few, people often skip the test set: train on 6,000 good engines, and put the remaining 4,000 good engines plus **all** the anomalies into the cross-validation set. With only 2 flawed engines, for example, there is not enough data for a separate test set. The downside is that after tuning on the cross-validation set you have no fair way to estimate future performance, and there is a higher risk of overfitting your choices of $\varepsilon$ and features to that set.

## Evaluating on CV / test

Fit $p(x)$ on the training set, then predict on each CV or test example:

$$\hat{y} = 1 \text{ (anomalous) if } p(x) < \varepsilon, \qquad \hat{y} = 0 \text{ otherwise}$$

The data is highly skewed — for example 10 positive (anomalous) examples against 2,000 negative ones — so plain classification accuracy is not a good metric. Instead, look at true/false positives and negatives, and metrics like **precision**, **recall**, or the **F1 score**, which work better for skewed data. At minimum, check how many anomalies the system finds and how many normal examples it wrongly flags, and use that to choose $\varepsilon$.

This raises a question: if we have some labeled examples, why not just use supervised learning? That comparison is the next video.

## Try it yourself

1. You have 8,000 good engines and only 4 known anomalies. Would you make a separate test set? What split would you use instead?
2. Why is accuracy a poor metric when the CV set has 10 anomalies and 2,000 normal examples?

## Links

- Previous: [[10 - Anomaly detection algorithm]]
- Next: [[12 - Anomaly detection vs supervised learning]]
