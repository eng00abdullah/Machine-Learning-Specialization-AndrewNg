# Choosing what features to use

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 13 of 13 (15 min) — Arabic version: [[13 - Choosing what features to use - عربي]]

## Feature choice matters more here

In supervised learning, a few irrelevant features are often fine, because the labels give the algorithm enough signal to figure out what to ignore. Anomaly detection learns from unlabeled data, so it is much harder for it to ignore bad features. Careful feature choice is even more important here.

## Make features roughly Gaussian

Since we model each feature with a Gaussian, it helps if the feature actually looks Gaussian. Plot a histogram of the feature (with `plt.hist`) and check for a symmetric bell shape. If it is strongly skewed instead, transform it to make it more Gaussian. Common transforms:

- $\log(x_1)$ instead of $x_1$
- $\log(x_2 + c)$ for some constant $c$ (for example $\log(x_2 + 1)$); a larger $c$ transforms the distribution less, so try a few values
- $\sqrt{x}$, i.e. $x^{1/2}$
- $x^{1/3}$, or other powers like $x^{0.4}$

The chart below shows a skewed feature becoming more Gaussian after a transform such as a log or a fractional power.

![](../Charts/chart-feature-transform.png)

In a notebook this is quick to explore: plot `plt.hist(x, bins=50)`, then try transforms and re-plot. For example, $\sqrt{x}$ might look somewhat more Gaussian, $x^{0.25}$ might go too far, and $x^{0.4}$ might look just right — then replace $x$ with $x^{0.4}$.

One practical trick: $\log(x)$ breaks when $x$ contains zeros, since $\log(0)$ is undefined. Add a tiny constant instead, like $\log(x + 0.001)$, and adjust that constant to make the histogram look more symmetric.

There are automatic ways to measure how Gaussian a distribution is, but in practice trying a few values and picking what looks right works well. Whatever transform you apply to the training set, apply the **same transform** to the cross-validation and test data.

## Error analysis: find features that expose missed anomalies

We want $p(x) \geq \varepsilon$ for normal examples and $p(x) < \varepsilon$ for anomalies. The common failure is that $p(x)$ is large for both — an anomalous example sits inside the cloud of normal points on the current features, so it is not flagged.

When that happens, look at the missed example and ask what makes it anomalous. If you can find a new feature where it takes an unusually large or small value, adding that feature helps. Example: detecting fraudulent users. On $x_1$ = number of transactions, the user looks normal. But if their typing speed is insanely fast, adding $x_2$ = typing speed makes the point stand out clearly, and the fitted Gaussians will assign it low probability.

So the development loop is: train the model, see which anomalies in the cross-validation set it misses, inspect those examples, and create new features that make them stand out.

## Combining features

New features can also be combinations of old ones. Monitoring data-center computers, start with features like memory use, disk accesses per second, CPU load, and network traffic volume. A strange machine might have very high CPU load but very low network traffic — neither feature alone is that unusual (video-streaming machines have high CPU and high traffic; idle ones have low both), but the combination is. So create a new feature:

$$x_5 = \frac{\text{CPU load}}{\text{network traffic}}$$

(or a variant like CPU load squared divided by network traffic). The goal is features where $p(x)$ stays large for normal examples but becomes small for the anomalies in the cross-validation set.

That wraps up the week: clustering with K-means and anomaly detection. Next week is recommender systems — how websites decide what products or movies to recommend.

## Try it yourself

1. A feature's histogram is heavily skewed with many zeros. Name two transforms you could try, and how you would handle the zeros for a log transform.
2. A hacked computer has normal CPU load and normal network traffic separately, but the combination is unusual. What new feature could expose it?

## Links

- Previous: [[12 - Anomaly detection vs supervised learning]]
