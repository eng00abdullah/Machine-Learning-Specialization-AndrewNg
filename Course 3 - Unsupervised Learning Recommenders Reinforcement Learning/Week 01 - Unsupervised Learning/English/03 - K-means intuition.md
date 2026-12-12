# K-means intuition

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 3 of 13 (7 min) — Arabic version: [[03 - K-means intuition - عربي]]

## The setup

Take a dataset of 30 unlabeled points, and ask K-means to find two clusters ($K = 2$). The algorithm starts by randomly guessing where the two cluster centers might be. These centers are called **cluster centroids** — say a red cross and a blue cross. The first guess is usually not very good, but it is a start.

## The two steps, repeated

K-means then repeats two steps over and over:

1. **Assign points to centroids.** Go through all 30 examples $x^{(1)}$ to $x^{(30)}$ and assign each point to whichever centroid it is closer to. In the video this is shown by painting each point red or blue.
2. **Move the centroids.** Take all the red points, compute their average location, and move the red centroid there. Do the same for the blue points.

The chart below shows these two steps — assign, then move — repeating until nothing changes.

![](../Charts/chart-kmeans-steps.png)

After the centroids move, some points may now be closer to the other centroid, so on the next assignment step a few points change color. Then the centroids move again to the new averages, and so on.

## Convergence

Eventually repeating the two steps stops changing anything: no point switches cluster and the centroids stay put. At that point K-means has **converged**. In the 30-point example it ends up finding the upper group as one cluster and the lower group as the second, which looks like a good grouping.

So the whole idea is just: assign every point to its nearest centroid, then move each centroid to the mean of the points assigned to it, and repeat.

## Try it yourself

1. With $K = 2$, a point is closer to the red centroid before the move step, but closer to the blue centroid after it. What happens to that point in the next assignment step?
2. How do you know when K-means has converged?

## Links

- Previous: [[02 - What is clustering]]
- Next: [[04 - K-means algorithm]]
