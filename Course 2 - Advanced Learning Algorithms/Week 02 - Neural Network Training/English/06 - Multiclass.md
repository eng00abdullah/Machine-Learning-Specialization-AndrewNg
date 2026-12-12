# Multiclass

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 6 of 15 (6 min) — Arabic version: [[06 - Multiclass - عربي]]

## More than two labels

**Multiclass classification**: $y$ takes one of a small number of discrete categories — more than two. Examples:

- Handwritten digits 0–9 for reading postal/zip codes (10 classes).
- Which of 3–5 diseases a patient has.
- Visual defect inspection: does this pill have a scratch, discoloration, or a chip defect?

With binary classification you estimate $P(y=1)$. With four classes you estimate $P(y=1), P(y=2), P(y=3), P(y=4)$, and the decision boundary carves the feature space into four regions instead of two.

The chart below shows a four-class dataset and the kind of boundary that separates it.

![](../Charts/chart-multiclass.png)

Next: softmax regression, the generalization of logistic regression that produces these probabilities, then putting it in a network's output layer.

## Try it yourself

1. Is "which of 5 diseases" multiclass or regression? Why?
2. How many probabilities does a 10-class model output, and what must they sum to?

## Links

- Previous: [[05 - Why do we need activation functions]]
- Next: [[07 - Softmax]]
