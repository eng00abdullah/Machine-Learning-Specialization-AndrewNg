# Motivations

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 1 of 8 (7 min) — Arabic version: [[01 - Motivations - عربي]]

## Classification: y is one of a few values

Last week was linear regression, which predicts a number. This week is **classification**: the output $y$ can only take one of a small handful of values. Examples Ng gives:

- Is this email spam? No or yes.
- Is this online financial transaction fraudulent? (Work Ng once did himself — stopping people stealing money.)
- Is this tumor malignant or not?

When there are only two possible outputs it is **binary classification**. The two classes are called, interchangeably: no/yes, false/true, or **0/1**. Following the computer science convention (0 = false, 1 = true), this course mostly writes $y \in \{0, 1\}$ because that fits the algorithms easiest.

Terminology:

- **Negative class** = the 0 / false class (e.g. not spam).
- **Positive class** = the 1 / true class (e.g. spam).

Positive/negative here does not mean good/bad — it just means absence vs presence of the thing you are looking for (spam, fraud, malignancy). Which class you call 1 is somewhat arbitrary; another engineer could swap them and call the good email or the healthy patient the positive class.

## Why not just use linear regression?

Plot the tumor data with size on the horizontal axis and $y$ (0 or 1) on the vertical axis, and fit a straight line. The line predicts values below 0 and above 1 too, but you can fix that with a **threshold** of 0.5: predict $y = 0$ when $f(x) < 0.5$, predict $y = 1$ when $f(x) \geq 0.5$. The threshold crosses the line at some tumor size, and that vertical dividing line separates the predictions. On this dataset it looks reasonable.

Now add one more training example: a very large malignant tumor, far to the right. It should not change how you classify the other tumors — the old dividing line still makes sense. But the best-fit line tilts toward the new point, so the 0.5 crossing moves right, and tumors that were correctly called malignant are now predicted benign. One example that should change nothing made the classifier much worse.

This chart shows exactly that failure — the boundary moves from about $x = 3.3$ to about $x = 3.8$ after adding a single far-away malignant example:

![](../Charts/chart-linear-fails.png)

## The fix coming next: logistic regression

**Logistic regression** fits a curve whose output is always between 0 and 1, which avoids this problem. Despite "regression" in the name — a historical accident — it is a classification algorithm, one of the most popular and widely used learning algorithms today. Do not let the name confuse you: it solves binary classification with $y$ equal to 0 or 1.

## Try it yourself

1. For spam filtering, which class is positive and which is negative? Could you swap them?
2. In the tumor example, why does adding one huge malignant tumor hurt the linear-regression classifier even though the example is correctly labeled?

## Links

- Next: [[02 - Logistic regression]]
