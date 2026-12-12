# Choosing the number of clusters

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 7 of 13 (7 min) — Arabic version: [[07 - Choosing the number of clusters - عربي]]

## Often there is no single right K

For many datasets the right number of clusters is genuinely ambiguous. Show the same data to different people and some will see two clusters, others four, others three — and they can all be right, because with no labels there is no "correct answer" to match.

## The elbow method

One technique from the literature is the **elbow method**: run K-means for several values of $K$ and plot the distortion $J$ against $K$. $J$ is high with few clusters and decreases as $K$ grows. If the curve drops fast and then flattens, the bend — the "elbow", like the bend in an arm — suggests a value of $K$. In the video's example, $J$ falls rapidly up to $K = 3$ and more slowly after that, so you might choose $K = 3$.

The chart below shows the elbow method, with the bend at $K = 3$ where the distortion stops dropping quickly.

![](../Charts/chart-elbow.png)

In practice this is not used that often, because many real curves just decrease smoothly with no clear elbow to pick from.

One thing that does **not** work: choosing $K$ to minimize $J$. More clusters almost always reduce $J$, so that rule would just push you to the largest possible $K$.

## Choose K by the downstream purpose

Usually you run K-means to get clusters you will use for something else, so evaluate $K$ by how well it serves that later purpose.

T-shirt sizing again: $K = 3$ gives small, medium, and large; $K = 5$ gives extra small through extra large. Both are valid groupings. The choice is a business trade-off — five sizes fit people better, but manufacturing and shipping five types costs more than three. Run both, look at the solutions, and decide based on that trade-off.

The programming exercise has a similar example with image compression, where $K$ trades off how good the compressed image looks against how small the file is.

That finishes K-means, our first unsupervised learning algorithm. Next is anomaly detection: finding unusual or anomalous things in a dataset.

## Try it yourself

1. Why would picking $K$ to minimize the distortion $J$ always give a silly answer?
2. For the t-shirt business, name one benefit of $K = 5$ over $K = 3$ and one cost.

## Links

- Previous: [[06 - Initializing K-means]]
- Next: [[08 - Finding unusual events]]
