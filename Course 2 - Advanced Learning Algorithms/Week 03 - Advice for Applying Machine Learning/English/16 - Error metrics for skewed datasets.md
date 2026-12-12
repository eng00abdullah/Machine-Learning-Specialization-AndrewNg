# Error metrics for skewed datasets

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 16 of 17 (13 min) — Arabic version: [[16 - Error metrics for skewed datasets - عربي]]

## When accuracy lies

A dataset is skewed when the ratio of positive to negative examples is far from 50–50. Suppose you're building a classifier to detect a rare disease, $y=1$ if the disease is present and $y=0$ otherwise, and you get 1% error on the test set — 99% correct. That sounds great, until you hear that only 0.5% of patients actually have the disease. A dumb program that always prints $\hat{y}=0$ would get 99.5% accuracy (0.5% error) and "beat" your learning algorithm, while being completely useless as a diagnostic tool.

So with skewed classes, accuracy alone can't tell you whether 1% error is good or bad, or which of 99.5%, 99.2% and 99.6% accuracy is really the best algorithm. The lowest-error one might be the one that never diagnoses anybody, while a 1%-error algorithm that actually finds some patients could be far more useful.

The chart below compares the always-zero program against a real classifier on this rare-disease example.

![](../Charts/chart-skewed-accuracy.png)

## The confusion matrix

Instead, evaluate with a confusion matrix: a 2×2 table of actual class (1 or 0) against predicted class (1 or 0), counted on the cross-validation or test set. Example with 100 examples:

|  | Actual 1 | Actual 0 |
|---|---|---|
| Predicted 1 | 15 | 5 |
| Predicted 0 | 10 | 70 |

So 25 examples are actually positive and 75 actually negative. The four cells have names:

- True positive (TP): predicted 1, actual 1 — here 15.
- False positive (FP): predicted 1, actual 0 — here 5.
- False negative (FN): predicted 0, actual 1 — here 10.
- True negative (TN): predicted 0, actual 0 — here 70.

## Precision and recall

Two metrics built from these cells, with $y=1$ as the rare class you want to detect:

$$\text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}} = \frac{\text{true positives}}{\text{number predicted positive}}$$

Precision asks: of all the patients we said have the disease, what fraction actually do? Here $\frac{15}{15+5} = \frac{15}{20} = 0.75$, so when the algorithm says "disease", it's right 75% of the time.

$$\text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}} = \frac{\text{true positives}}{\text{number of actual positives}}$$

Recall asks: of all the patients who actually have the disease, what fraction did we catch? Here $\frac{15}{15+10} = \frac{15}{25} = 0.60$, so it finds 60% of them.

These metrics expose the always-zero trick: it has no true positives, so its recall is $\frac{0}{\text{actual positives}} = 0$ (and its precision is technically $\frac{0}{0}$, undefined, but by convention we call it 0). In general, an algorithm with zero precision or zero recall is not useful. When a class is rare, you want both numbers decently high: precision says your positive calls can be trusted, recall says you're actually finding a reasonable fraction of the real cases.

## Try it yourself

1. A spam filter on 200 emails gives TP = 40, FP = 10, FN = 10, TN = 140. Compute its precision and recall.
2. Only 1% of transactions are fraud. A model that always predicts "not fraud" has what accuracy, and what recall?

## Links

- Previous: [[15 - Fairness bias and ethics]]
- Next: [[17 - Trading off precision and recall]]
