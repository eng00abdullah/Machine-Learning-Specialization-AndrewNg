# Anomaly detection algorithm

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 10 of 13 (11 min) — Arabic version: [[10 - Anomaly detection algorithm - عربي]]

## Modeling p(x) with many features

Now each example $x$ is a vector with $n$ features (for the aircraft engine, $n = 2$: heat and vibration; in practice $n$ can be dozens or hundreds). We model the probability of the whole vector as a product over features:

$$p(x) = p(x_1)\, p(x_2) \cdots p(x_n) = \prod_{j=1}^{n} p(x_j;\, \mu_j, \sigma_j^2)$$

Each feature $x_j$ gets its own Gaussian with its own mean $\mu_j$ and variance $\sigma_j^2$ — for example, $\mu_1, \sigma_1^2$ describe the heat feature and $\mu_2, \sigma_2^2$ describe the vibration feature. The symbol $\prod$ is like $\sum$ but for multiplying instead of adding. (This product corresponds to assuming the features are statistically independent; the algorithm often works fine even when they are not.)

Why multiply? Suppose there is a $1/10$ chance an engine runs unusually hot and a $1/20$ chance it vibrates unusually hard. The chance of both at once is $\frac{1}{10} \times \frac{1}{20} = \frac{1}{200}$ — very unlikely.

## The algorithm

1. Choose features $x_i$ that might indicate anomalous examples.
2. Fit the parameters for each feature $j = 1, \dots, n$ on the training set:

$$\mu_j = \frac{1}{m} \sum_{i=1}^{m} x_j^{(i)}, \qquad \sigma_j^2 = \frac{1}{m} \sum_{i=1}^{m} \left(x_j^{(i)} - \mu_j\right)^2$$

   (Vectorized, $\mu$ is just the average of the training examples.)
3. For a new example $x$, compute

$$p(x) = \prod_{j=1}^{n} \frac{1}{\sqrt{2\pi}\,\sigma_j} \exp\left(-\frac{(x_j - \mu_j)^2}{2\sigma_j^2}\right)$$

4. If $p(x) < \varepsilon$, flag it as an anomaly.

The intuition: if even one feature is unusually large or small compared to the training data, its term in the product is tiny, so the whole product $p(x)$ becomes tiny. The algorithm is a systematic way of checking whether any feature looks abnormal.

## Worked example

A dataset with two features where $x_1$ ranges over much larger values than $x_2$. Fitting gives $\mu_1 = 5$, $\sigma_1 = 2$ for the first feature and $\mu_2 = 3$, $\sigma_2 = 1$ for the second. Multiplying $p(x_1) \cdot p(x_2)$ gives a surface that is high near the middle and low far away.

The chart below shows this example with $\varepsilon = 0.02$: one test point near the data and one far from it.

![](../Charts/chart-anomaly-contours.png)

- $x_{\text{test}}^{(1)}$, near the middle: $p(x_{\text{test}}^{(1)}) \approx 0.4$, much bigger than $\varepsilon = 0.02$, so it looks normal.
- $x_{\text{test}}^{(2)}$, at about $x_1 = 8$, $x_2 = 0.5$: $p(x_{\text{test}}^{(2)}) = 0.0021$, much smaller than $\varepsilon$, so it is flagged as an anomaly.

> [!note] Small correction to the video's numbers: with $\mu_1 = 5, \sigma_1 = 2, \mu_2 = 3, \sigma_2 = 1$, the largest possible $p(x)$ is about $0.08$ (at the center), and $x_{\text{test}}^{(2)}$ gives $p(x) \approx 0.0011$ — see the chart and week01_code.py. The conclusion is unchanged: the first point is well above $\varepsilon = 0.02$ and the second well below it.

How to choose $\varepsilon$, and how to tell whether the system is working well, is the next video.

## Try it yourself

1. A new example has $p(x_1) = 0.3$ and $p(x_2) = 0.01$. What is $p(x)$, and is it flagged if $\varepsilon = 0.02$?
2. Why does one very abnormal feature make the whole $p(x)$ small, even if all other features are normal?

## Links

- Previous: [[09 - Gaussian normal distribution]]
- Next: [[11 - Developing and evaluating an anomaly detection system]]
