# K-means algorithm

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 4 of 13 (9 min) — Arabic version: [[04 - K-means algorithm - عربي]]

## Notation

- $K$ = number of clusters we ask for.
- $\mu_1, \mu_2, \dots, \mu_K$ = the cluster centroids. Each $\mu_k$ is a vector with the same dimension as the training examples (if each $x^{(i)}$ has $n$ features, so does each $\mu_k$).
- $c^{(i)}$ = index (from 1 to $K$) of the cluster that example $x^{(i)}$ is currently assigned to.

## The algorithm

First, randomly initialize the $K$ centroids $\mu_1, \dots, \mu_K$. Then repeat the two steps:

**Step 1 — assign points to centroids.** For each example $i = 1, \dots, m$, set $c^{(i)}$ to the index of the closest centroid:

$$c^{(i)} = \arg\min_k \left\| x^{(i)} - \mu_k \right\|^2$$

Here $\|x^{(i)} - \mu_k\|$ is the distance between the point and the centroid (the L2 norm). Using the squared distance is more convenient in code and picks the same closest centroid. For example, if $x^{(1)}$ is closer to centroid 1 then $c^{(1)} = 1$; if $x^{(12)}$ is closer to centroid 2 then $c^{(12)} = 2$.

**Step 2 — move the centroids.** For each cluster $k = 1, \dots, K$, set $\mu_k$ to the mean of the points assigned to it:

$$\mu_k = \frac{1}{\text{number of points with } c^{(i)} = k} \sum_{i:\, c^{(i)} = k} x^{(i)}$$

For example, if cluster 1 has examples 1, 5, 6, and 10 assigned to it, then $\mu_1 = \frac{1}{4}(x^{(1)} + x^{(5)} + x^{(6)} + x^{(10)})$. In practice this means averaging the $x_1$ values and the $x_2$ values (and so on for each feature) separately.

## Corner case: an empty cluster

If a cluster ends up with zero points assigned to it, the mean is not defined. The most common fix is to just eliminate that cluster, leaving $K - 1$ clusters. If you really need $K$ clusters, you can randomly reinitialize that centroid and hope it attracts some points next time.

## Clusters do not need to be well separated

K-means is often used even when the data has no clear separated groups. Example: sizing t-shirts. Collect heights and weights of likely buyers; people vary continuously, with no obvious clusters. Running K-means with $K = 3$ still splits them into three groups, which you can use as small, medium, and large — the centroids suggest the most representative height and weight each size should fit.

The chart below shows the t-shirt sizing example, where K-means with three clusters splits continuously varying heights and weights into S, M, and L groups.

![](../Charts/chart-tshirt.png)

So: initialize centroids randomly, then repeatedly assign points and move centroids. The next video shows this is actually optimizing a specific cost function, which is why it converges.

## Try it yourself

1. Cluster 2 has points $(2, 4)$, $(4, 6)$, and $(6, 8)$ assigned to it. What is the new $\mu_2$?
2. A point is at distance 3 from $\mu_1$ and distance 5 from $\mu_2$. What is its $c^{(i)}$, and does using squared distances change the answer?

## Links

- Previous: [[03 - K-means intuition]]
- Next: [[05 - Optimization objective]]
