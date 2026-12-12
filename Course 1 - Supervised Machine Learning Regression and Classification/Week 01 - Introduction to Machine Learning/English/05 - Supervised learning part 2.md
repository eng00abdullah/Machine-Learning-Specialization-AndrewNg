# Supervised learning part 2

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 5 of 20 (7 min) — Arabic version: [[05 - Supervised learning part 2 - عربي]]

## Classification = predicting categories

The second major type of supervised learning is **classification**: predict one of a small number of possible outputs, called classes or categories.

Example: breast cancer detection. A tumor is either benign (not cancerous, label 0) or malignant (cancerous, label 1). Plot tumor size against the label: the vertical axis only takes the values 0 and 1. A new patient walks in with a lump of a given size — benign or malignant?

That small, finite set of outputs is what makes it classification, unlike regression where any number in between (0.5, 1.7, ...) is possible.

## More than two classes

Classification is not limited to two outputs. If a malignant tumor could be cancer type 1 or type 2, there are three possible categories: 0, 1, 2. Categories do not have to be numbers either — cat vs dog in a picture, benign vs malignant. "Output classes" and "output categories" mean the same thing.

## More than one input

Add the patient's age as a second input. Now benign examples are circles and malignant are crosses on a 2D plot (tumor size, age), and the learning algorithm finds a **boundary line** separating them. A new patient below the line is more likely benign.

Real problems use many more inputs: Ng's friends working on breast cancer detection also use clump thickness, uniformity of cell size, uniformity of cell shape, and more.

Two inputs, two categories, and the boundary the algorithm learns:

![](../Charts/chart-classification.png)

## Recap

- Regression: predict a number from infinitely many possibilities (house prices).
- Classification: predict a category from a small set (benign/malignant, cat/dog).

## Try it yourself

1. A model predicts whether an email is spam, promotion, or social. Regression or classification? How many classes?
2. In the tumor example, what does the boundary line do, and what happens with more inputs?

## Links

- Previous: [[04 - Supervised learning part 1]]
- Next: [[06 - Unsupervised learning part 1]]
