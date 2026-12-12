# Optimization objective

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 5 of 13 (11 min) — Arabic version: [[05 - Optimization objective - عربي]]

## K-means has a cost function too

Supervised algorithms pose a cost function and optimize it with gradient descent. K-means is also minimizing a specific cost function, just with a different optimization procedure — the assign-and-move steps from the last video.

Recall $c^{(i)}$ is the index of the cluster example $x^{(i)}$ is assigned to, and $\mu_k$ is the location of centroid $k$. So $\mu_{c^{(i)}}$ is the location of the centroid that example $i$ belongs to. For example, look up $c^{(10)}$ to see which cluster example 10 is in, then $\mu_{c^{(10)}}$ is that cluster's centroid.

The cost function is:

$$J(c^{(1)}, \dots, c^{(m)}, \mu_1, \dots, \mu_K) = \frac{1}{m} \sum_{i=1}^{m} \left\| x^{(i)} - \mu_{c^{(i)}} \right\|^2$$

In words, $J$ is the average squared distance from each training example to the centroid of its assigned cluster. This cost function is also called the **distortion** function.

The chart below shows the distortion $J$ decreasing (or staying the same) on every iteration as K-means runs.

![](../Charts/chart-distortion.png)

## Why the two steps minimize J

Each step holds one set of variables fixed and improves the other:

- **Assign step** updates $c^{(1)}, \dots, c^{(m)}$ while keeping the centroids fixed. For a single point, the term $\|x^{(i)} - \mu_{c^{(i)}}\|^2$ is smallest when the point is assigned to the closest centroid — exactly what the assign step does.
- **Move step** updates $\mu_1, \dots, \mu_K$ while keeping the assignments fixed. Setting each centroid to the mean of its assigned points is the choice that minimizes the squared distances.

Small example for the move step: a cluster with two points, at 1 and 11 on a line. If the centroid sits somewhere giving distances 1 and 9, the average squared distance is $\frac{1}{2}(1^2 + 9^2) = \frac{1}{2}(1 + 81) = 41$. Moving the centroid to the mean, $(1 + 11)/2 = 6$, gives distances 5 and 5, so the average squared distance is $\frac{1}{2}(5^2 + 5^2) = 25$ — much smaller. The mean really is the best location.

## What this gives us

- **Convergence is guaranteed.** Every iteration, $J$ should go down or stay the same. If it ever goes up, there is a bug in the code.
- **A stopping test.** If $J$ stays the same for an iteration, K-means has converged and you can stop. If $J$ is only decreasing very slowly, you might also decide it is close enough and stop rather than spend more compute.
- **A way to compare runs.** The cost function lets us try multiple random initializations and pick the best one — that is the next video.

## Try it yourself

1. Two points at 0 and 10 are in one cluster, with the centroid at 0. Compute the average squared distance, then recompute it with the centroid at the mean. Which is smaller?
2. While running K-means, $J$ goes from 12.0 to 9.5 to 10.1. What does that tell you?

## Links

- Previous: [[04 - K-means algorithm]]
- Next: [[06 - Initializing K-means]]
