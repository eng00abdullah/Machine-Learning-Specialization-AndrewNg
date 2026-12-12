# Trading off precision and recall

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 17 of 17 (10 min) — Arabic version: [[17 - Trading off precision and recall - عربي]]

## The threshold controls the trade-off

Ideally you want both high precision (when you say a patient has the rare disease, you're probably right) and high recall (when a patient has it, you probably catch them). In practice there's a trade-off, and you control it with the decision threshold. Logistic regression outputs $f(\vec{x})$ between 0 and 1; normally you predict 1 if $f(\vec{x}) \geq 0.5$ and 0 otherwise, but that 0.5 is your choice.

Raise the threshold, say to 0.7 or even 0.9, and you predict 1 only when quite confident — worth it if a positive call means invasive, expensive treatment and the disease isn't too bad left alone. Precision goes up, because your positive calls are more likely correct, but recall goes down, because you call fewer positives and miss more real cases.

Lower the threshold, say to 0.3, and you predict 1 whenever there's at least a 30% chance — worth it if treatment is cheap and safe but missing the disease is dangerous. Recall goes up, precision goes down.

Sweeping the threshold from 0.99 down to 0.01 traces out a precision–recall curve, and picking a threshold means picking a point on it that balances the cost of false positives against false negatives. Cross-validation can't pick this for you; for many applications you choose it manually based on what the errors cost.

The chart below shows how precision and recall move in opposite directions as the threshold changes.

![](../Charts/chart-precision-recall.png)

## Combining them: the F1 score

With two metrics, comparing algorithms gets awkward. Suppose three algorithms have (precision, recall) of (0.5, 0.4), (0.7, 0.1) and (0.02, 1.0). Algorithm 2 has the best precision, algorithm 3 the best recall, algorithm 1 is in between — none is obviously best. Averaging precision and recall gives 0.45, 0.4 and about 0.5, which would pick algorithm 3, even though its precision of 0.02 means it's basically calling everyone positive. So the plain average is a bad way to combine them.

Instead, use the F1 score, which averages $\frac{1}{P}$ and $\frac{1}{R}$ and then takes the inverse, so it pays much more attention to whichever of $P$ and $R$ is smaller:

$$F_1 = \frac{1}{\frac{1}{2}\left(\frac{1}{P} + \frac{1}{R}\right)} = \frac{2PR}{P+R}$$

(This is the harmonic mean of $P$ and $R$.) For the three algorithms, $F_1$ is 0.444, 0.175 and 0.0392 — notice how each score sits much closer to the lower of the two numbers. F1 picks algorithm 1, the balanced one. You can also use F1 to automatically choose a threshold: try several values, compute precision, recall and F1 on the cross-validation set, and keep the threshold with the highest F1.

## Try it yourself

1. A model has precision 0.8 and recall 0.2. Compute its F1 score. Why is it so much lower than the average, 0.5?
2. For a cancer screening test where follow-up is cheap but missing a case is deadly, would you raise or lower the threshold from 0.5? What happens to precision and recall?

## Links

- Previous: [[16 - Error metrics for skewed datasets]]
