# Initializing K-means

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 6 of 13 (9 min) — Arabic version: [[06 - Initializing K-means - عربي]]

## How to initialize the centroids

First, $K$ should be less than the number of training examples $m$ — with $K > m$ there are not even enough points for one per cluster. (In our running example, $K = 2$ and $m = 30$.)

The most common initialization is simple: **randomly pick $K$ training examples and set the centroids $\mu_1, \dots, \mu_K$ to their locations.** This is slightly different from the earlier illustrations, where the crosses were placed at random points rather than on top of actual examples, just to make the pictures clearer.

## Local optima

The catch is that different random initializations can lead to different final clusterings. With $K = 3$, one initialization might find three clean clusters, while another — say, two centroids starting inside the same group of points and one in another group — ends up with a noticeably worse grouping. That worse result is a **local optimum** (local minimum) of the distortion $J$: K-means minimized $J$ as far as it could from that starting point, but got stuck.

The chart below shows how different initializations can land in different local optima, some clearly better than others.

![](../Charts/chart-local-optima.png)

In the good clustering, each centroid is close to its own points, so $J$ is small. In the bad ones, one centroid has large distances to many of its points, so $J$ is larger.

## Multiple random initializations

The fix is to run K-means many times and keep the best result:

1. Randomly initialize the centroids by picking $K$ training examples.
2. Run K-means to convergence.
3. Compute the distortion $J$ for that solution.
4. Repeat, then pick the clustering with the **lowest** $J$.

Running this somewhere between 50 and 1000 times is common. More than about 1000 tends to get computationally expensive with diminishing returns, while even 50 or 100 restarts often give a much better result than a single run. In practice, almost always use more than one random initialization.

## Try it yourself

1. You run K-means three times and get distortions $J = 8.2$, $J = 5.7$, and $J = 9.1$. Which clustering do you keep, and why?
2. Why is $K > m$ a bad idea?

## Links

- Previous: [[05 - Optimization objective]]
- Next: [[07 - Choosing the number of clusters]]
