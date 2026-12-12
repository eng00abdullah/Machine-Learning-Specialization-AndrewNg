# Cheat Sheet - Week 01: Unsupervised Learning

Course: Unsupervised Learning, Recommenders, Reinforcement Learning (Andrew Ng, Coursera)

## Clustering

**Clustering** is unsupervised: the data has features $x$ but no labels $y$, and the algorithm groups points that look similar. Contrast supervised binary classification, where every training example comes with a label. Typical uses: grouping news stories by topic, segmenting customers for marketing, grouping genes or astronomical objects, and image compression by grouping pixel colours.

## K-means intuition

Pick $K$ (the number of clusters) and start with $K$ **cluster centroids** $\mu_1, \dots, \mu_K$. Then repeat two steps until the assignments stop changing:

1. **Assign**: each point joins the cluster whose centroid is closest to it.
2. **Move**: each centroid moves to the average (mean) of the points assigned to it.

A cluster with no points assigned to it is usually dropped (so you end up with $K-1$ clusters) or, less commonly, its centroid is re-initialised at random.

## K-means algorithm

Notation: $c^{(i)}$ = index of the cluster example $i$ is assigned to (from $1$ to $K$); $\mu_k$ = centroid of cluster $k$; $\mu_{c^{(i)}}$ = centroid of the cluster example $i$ belongs to.

- Randomly initialise $\mu_1, \dots, \mu_K$.
- Repeat: for each $i$, set $c^{(i)}$ to the $k$ minimising $\|x^{(i)} - \mu_k\|^2$; then for each $k$, set $\mu_k$ to the mean of all points with $c^{(i)} = k$.

## Optimization objective (distortion)

K-means minimises the **distortion function** $J$, the average squared distance from each point to its assigned centroid:

$$J(c^{(1)}, \dots, c^{(m)}, \mu_1, \dots, \mu_K) = \frac{1}{m} \sum_{i=1}^{m} \|x^{(i)} - \mu_{c^{(i)}}\|^2$$

- The assign step minimises $J$ over the $c^{(i)}$ with the centroids fixed.
- The move step minimises $J$ over the $\mu_k$ with the assignments fixed: the mean is the best centroid. Two-point example: points at $1$ and $11$, centroid at $2$ gives $J = \frac{1}{2}(1^2 + 9^2) = 41$; moving the centroid to the mean $6$ gives $J = \frac{1}{2}(5^2 + 5^2) = 25$.
- So $J$ should go down (never up) on every iteration; if it does not, there is a bug. K-means can still converge to a **local optimum** that depends on the initialisation.

## Initialising K-means

Choose $K$ training examples at random and use them as the initial centroids (random initialisation). Because different starts can end at different local optima, run K-means many times — typically **50 to 1000 random restarts** (fewer when $K$ is large, to save compute) — and keep the run with the **lowest distortion $J$**.

## Choosing the number of clusters

There is no single correct $K$; it depends on what the clustering is for.

- **Elbow method**: plot $J$ against $K$. $J$ always decreases as $K$ grows, but sometimes there is a clear "elbow" where extra clusters stop helping much. Often there is no clear elbow, so this only sometimes works.
- **Downstream purpose**: choose $K$ by what you will do with the clusters. T-shirt sizing: $K = 3$ (S/M/L) fits customers less well than $K = 5$ (XS/S/M/L/XL), but 5 sizes cost more to manufacture and stock — pick based on that trade-off and on how well each size fits.

## Anomaly detection: density estimation

Learn a model $p(x)$ of what normal examples look like (**density estimation**), mostly from normal (non-anomalous) data. For a new example $x_{test}$:

- $p(x_{test}) < \epsilon$ → flag as an **anomaly** ($\epsilon$ is a small threshold you choose).
- $p(x_{test}) \ge \epsilon$ → looks normal.

Uses: fraud detection, manufacturing defects, monitoring computers in a data centre. Points far from where normal data concentrates get a low $p(x)$.

## Gaussian (normal) distribution

For one feature, with mean $\mu$ and variance $\sigma^2$ ($\sigma$ = standard deviation):

$$p(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

Estimate the parameters from $m$ examples (note the $1/m$, the machine-learning convention):

$$\mu = \frac{1}{m} \sum_{i=1}^{m} x^{(i)}, \qquad \sigma^2 = \frac{1}{m} \sum_{i=1}^{m} (x^{(i)} - \mu)^2$$

Smaller $\sigma$ means a taller, skinnier bell curve; the area under the curve is always $1$.

## Anomaly detection algorithm

Fit one Gaussian per feature, then multiply (this assumes the features are independent):

$$p(x) = p(x_1; \mu_1, \sigma_1^2) \cdot p(x_2; \mu_2, \sigma_2^2) \cdots p(x_n; \mu_n, \sigma_n^2) = \prod_{j=1}^{n} p(x_j; \mu_j, \sigma_j^2)$$

Flag $x$ as anomalous when $p(x) < \epsilon$. Example: $\mu_1 = 5$, $\sigma_1 = 2$, $\mu_2 = 3$, $\sigma_2 = 1$, $\epsilon = 0.02$. A point near the centre gives $p(x) \approx 0.4 \ge 0.02$ (normal); a far-off point such as $x_1 \approx 8$, $x_2 \approx 0.5$ gives $p(x) \approx 0.0021 < 0.02$ (anomaly). In effect, an example is flagged when one or more features are unusually large or small.

## Developing and evaluating the system

A few labelled anomalies make development much easier. Example: 10,000 good engines and 20 known anomalous ones.

| Set | Good examples | Anomalous examples | Used for |
|---|---|---|---|
| Training | 6,000 | 0 | Fit $p(x)$ |
| Cross validation | 2,000 | 10 | Tune $\epsilon$, choose features |
| Test | 2,000 | 10 | Final evaluation |

Predict $y = 1$ (anomaly) when $p(x) < \epsilon$, else $y = 0$. Because anomalies are rare, plain accuracy is misleading; use **precision**, **recall**, and the **F1 score**, or count true/false positives and false negatives directly:

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

**No-test-set alternative**: if anomalies are too few to split, put all of them (and the remaining good examples) in the cross-validation set and skip the test set. It works, but decisions about $\epsilon$ and features can overfit that set, so real-world performance may be worse than measured.

## Anomaly detection vs supervised learning

| | Anomaly detection | Supervised learning |
|---|---|---|
| Positive examples | Very few (0–20 is typical) | Many |
| Negative examples | Many | Many |
| Future positives | May look different from past ones | Similar to training positives |
| Examples | Fraud, manufacturing defects, machine monitoring | Spam filtering, weather prediction, cancer classification |

Fraud is anomaly detection because new fraud patterns keep appearing and positives are rare; spam is supervised because there are many labelled spam examples and future spam resembles past spam.

## Choosing features

- Prefer features that are roughly **Gaussian** for normal examples. Plot a histogram; if it is skewed, transform the feature to make it more Gaussian, e.g. $\log(x)$, $\log(x + c)$, $\sqrt{x} = x^{0.5}$, or $x^{0.4}$, trying a few options and keeping the one whose histogram looks most bell-shaped.
- **Error analysis**: look at anomalies the system misses (where $p(x)$ stayed large) and ask what distinguishes them; add a feature that captures that difference so $p(x)$ becomes small for them.
- **Ratio / combination features** often help: e.g. CPU load divided by network traffic, since a machine can be anomalous through an unusual combination even when each feature alone looks normal.

## Code check (week01_code.py)

K-means from scratch on 150 points (K = 3): distortion J falls 3.2457 -> 1.8717 -> 1.8433 and converges with cluster sizes 50/50/50. Elbow sweep (best of 20 restarts): J = 11.86, 5.81, 1.84, 1.58, ... for K = 1, 2, 3, 4, ... — elbow at K = 3. Gaussian anomaly detector on 6,000 training engines recovers mu = [4.98, 2.99], sigma = [2.00, 0.99]; epsilon chosen by CV F1 gives CV precision 0.889 / recall 0.800 / F1 0.842 and test precision 0.778 / recall 0.700 / F1 0.737 (7/10 anomalies caught, 2/2000 good engines wrongly flagged).
