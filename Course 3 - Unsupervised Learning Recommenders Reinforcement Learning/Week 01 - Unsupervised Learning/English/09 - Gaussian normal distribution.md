# Gaussian normal distribution

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 9 of 13 (10 min) — Arabic version: [[09 - Gaussian normal distribution - عربي]]

## The bell curve

The **Gaussian distribution**, also called the **normal distribution** (or bell-shaped distribution), describes the probability of a number $x$ using two parameters:

- $\mu$ (mu), the **mean** — the center of the curve.
- $\sigma$ (sigma), the **standard deviation** — the width of the curve. $\sigma^2$ is called the **variance**.

We write $x \sim \mathcal{N}(\mu, \sigma^2)$, and the probability density is:

$$p(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

One way to picture $p(x)$: draw many numbers from the distribution and plot a histogram. With 100 numbers it looks roughly bell-shaped; with a practically infinite number and very fine bins, the histogram becomes exactly this curve.

## How mu and sigma change the curve

The chart below shows how the mean $\mu$ moves the center and the standard deviation $\sigma$ controls the width.

![](../Charts/chart-gaussian.png)

- $\mu = 0$, $\sigma = 1$: centered at 0, standard width.
- $\mu = 0$, $\sigma = 0.5$ (variance $0.25$): still centered at 0, but much thinner — and taller, because the area under the curve must always equal 1.
- $\mu = 0$, $\sigma = 2$ (variance $4$): much wider, and shorter, again because the area stays 1.
- Increasing $\mu$ with $\sigma = 0.5$: the whole curve shifts right, same width.

## Fitting mu and sigma to data

Given $m$ training examples (the video uses 11 points on a line), estimate the parameters by:

$$\mu = \frac{1}{m} \sum_{i=1}^{m} x^{(i)}$$

$$\sigma^2 = \frac{1}{m} \sum_{i=1}^{m} \left(x^{(i)} - \mu\right)^2$$

That is, $\mu$ is just the average of the examples, and $\sigma^2$ is the average squared difference from that average. These are the **maximum likelihood estimates** for $\mu$ and $\sigma$. Some statistics classes divide by $m - 1$ instead of $m$ for the variance; in practice it makes very little difference, and this course uses $1/m$.

With the fitted curve, an example near the center has high $p(x)$ and looks normal, while an example far out in the tail has low $p(x)$ and looks anomalous.

This was for a single feature. Real anomaly detection usually has many features, and the next video extends this to that case.

## Try it yourself

1. Examples are $2, 4, 6$. Compute $\mu$ and $\sigma^2$ using the $1/m$ formulas.
2. If $\sigma$ gets smaller while $\mu$ stays fixed, what happens to the height of the curve, and why?

## Links

- Previous: [[08 - Finding unusual events]]
- Next: [[10 - Anomaly detection algorithm]]
