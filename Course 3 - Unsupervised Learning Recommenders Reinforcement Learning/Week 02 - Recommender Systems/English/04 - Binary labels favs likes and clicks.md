# Binary labels favs likes and clicks

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 4 of 15 (8 min) — Arabic version: [[04 - Binary labels favs likes and clicks - عربي]]

## From stars to yes/no labels

Many real recommender systems do not have star ratings at all. Instead the label is binary: the user liked or engaged with an item, or they did not. This video generalizes collaborative filtering to that setting. The change is very similar to going from linear regression to logistic regression back in Course 1.

In the movie example, a label of 1 might mean Alice watched Love at Last and Romance Forever all the way to the end, while a 0 might mean she started Nonstop Car Chases, watched a few minutes, and gave up. Or 1 could mean she explicitly pressed like or favourite, and 0 that she looked at the movie but did not. A question mark still means the item has not been shown to her yet, so she never had the chance to react to it.

If we can predict how likely each user is to like the items they have not seen, we can decide which ones to recommend.

## What 1, 0 and ? can mean

There are many ways to define the labels, depending on the application:

- **Online shopping:** 1 = the user bought the item after being shown it, 0 = shown but did not buy, ? = never shown the item.
- **Social media:** 1 = favourited or liked after being shown, 0 = shown but not liked, ? = not shown yet.
- **Time spent:** 1 = spent at least 30 seconds on the item (engaging), 0 = shown but spent less than 30 seconds, ? = not shown.
- **Online advertising:** 1 = clicked the ad, 0 = shown the ad but did not click, ? = not shown the ad.

The pattern is consistent: 1 means the user engaged after being shown the item (clicked, bought, liked, spent time), 0 means they were shown it and did not engage, and ? means it has not been shown to them yet. Often the labels are inferred from behaviour like this rather than asked for explicitly.

## The model: add the logistic function

Before, the predicted rating was $w^{(j)} \cdot x^{(i)} + b^{(j)}$, a linear-regression-style output that could be any number. For binary labels we instead predict the probability that $y^{(i,j)} = 1$ by passing that same quantity through the logistic (sigmoid) function $g$:

$$P\left(y^{(i,j)} = 1\right) = g\left(w^{(j)} \cdot x^{(i)} + b^{(j)}\right), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

So the model turns from something like linear regression into something like logistic regression, with the same parameters $w$, $b$ and learned item features $x$ as before.

## The cost function: binary cross-entropy

Squared error is not the right cost for binary labels, so swap it for the logistic regression loss. For a single example where the model predicts $f$ (a probability between 0 and 1) and the true label is $y$, the loss is

$$\text{loss}(f, y) = -y \log f - (1 - y) \log (1 - f)$$

This is the binary cross-entropy loss, the same one used for logistic regression and for binary classification with neural networks. It heavily penalizes confident wrong predictions: if $y = 1$ but $f$ is close to 0, $-\log f$ is huge.

The full collaborative filtering cost sums this loss over all the (item, user) pairs where a label exists, i.e. where $r(i,j) = 1$:

$$J(w, b, x) = \sum_{(i,j):\, r(i,j)=1} \text{loss}\left(g\left(w^{(j)} \cdot x^{(i)} + b^{(j)}\right),\, y^{(i,j)}\right)$$

Here $g(w^{(j)} \cdot x^{(i)} + b^{(j)})$ plays the role of $f$, the prediction. As before, we minimize over the user parameters $w, b$ and the item features $x$ together, so the features are still learned from the data rather than supplied by hand.

That is the whole generalization: same structure, sigmoid on the output, cross-entropy instead of squared error. It opens the algorithm up to a much wider range of applications — purchases, likes, clicks, watch time — anywhere the signal is engaged-or-not rather than stars.

The next videos cover implementation details that make the algorithm work better and run faster, starting with mean normalization.

## Try it yourself

1. For a shopping site, define what labels 1, 0 and ? would mean if the signal is "added to cart". Why is it important that ? is not just treated as 0?
2. If the model predicts $f = 0.9$ for an item the user actually liked ($y = 1$), is the loss large or small? What if $y = 0$?

## Links

- Previous: [[03 - Collaborative filtering algorithm]]
- Next: [[05 - Mean normalization]]
