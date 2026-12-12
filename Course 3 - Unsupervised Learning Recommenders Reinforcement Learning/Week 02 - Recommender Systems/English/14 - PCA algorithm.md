# PCA algorithm

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 14 of 15 (16 min, optional) — Arabic version: [[14 - PCA algorithm - عربي]]

Say your data has two features, $x_1$ and $x_2$, and you want to replace them with a single new feature. How do you choose the new axis, the $z$-axis, so that it captures the data well? This video works through how PCA makes that choice. Remember this is unsupervised learning: there are only the features, no label $y$. In the running example there are five training examples, one of them at $x_1 = 10$, $x_2 = 8$.

## Step 0: mean normalization (and feature scaling)

Before anything else, normalize each feature to have zero mean by subtracting its mean:

$$x_j^{(i)} := x_j^{(i)} - \mu_j, \qquad \mu_j = \frac{1}{m}\sum_{i=1}^{m} x_j^{(i)}$$

If the features are on very different scales, also apply feature scaling so their ranges are comparable. For example, in a housing dataset $x_1$ might be house size in square feet (1000, 2000, ...) while $x_2$ is the number of bedrooms (a small number). Without scaling, the large-scale feature would dominate the choice of axis just because of its units. From here on, assume the features are already mean-normalized (and scaled if needed), so the data is centered at the origin.

## Projection onto a candidate axis

Picking a $z$-axis means each example gets represented by its coordinate on that axis. Geometrically, you take each point and project it onto the axis: drop a line segment from the point to the axis at a 90-degree angle, and where it lands is the projected point. That one coordinate is the new feature value $z$ for that example.

Different choices of axis keep different amounts of information:

- If $z$ is just the old $x_1$ axis, the five projected points are still fairly spread apart. A decent amount of the variation (variance) in the original data survives, so this is not a bad choice.
- If $z$ is chosen badly, roughly across the direction the data spreads in, the five projections end up squished together. Their variance is much smaller, meaning most of the information about how the examples differ has been lost.
- The best choice is the axis along which the data spreads the most. The projections are far apart, so one number per example still captures a lot of the original variation.

That best axis is called the **principal component** (the first principal component): the axis that maximizes the variance of the projected data. If you ask PCA to reduce the data to one dimension, this is the axis it picks. You can feel this with a slider that rotates the $z$-axis over 10 training examples: at some angles the projected points bunch up and lose information, at the principal-component angle they spread out the most. Libraries like scikit-learn find this direction for you automatically (next video), but it helps to know the math underneath.

## The math: covariance, SVD, and $U_{\text{reduce}}$

Write the normalized data as a matrix $X$ with one training example per row. PCA first computes the covariance matrix:

$$\Sigma = \frac{1}{m} X^T X$$

$\Sigma$ is an $n \times n$ matrix (for $n$ features) that summarizes how the features vary together. Then it computes the singular value decomposition (SVD) of $\Sigma$:

$$[U, S, V] = \text{svd}(\Sigma)$$

The columns of $U$ are the principal component directions, ordered from most to least important, and the diagonal entries of $S$ tell you how much variance each direction captures. To reduce from $n$ features to $K$ new features, take the first $K$ columns of $U$:

$$U_{\text{reduce}} = \text{first } K \text{ columns of } U \quad (n \times K)$$

Then each example $x$ (an $n$-dimensional vector) is projected by a matrix multiplication:

$$z = U_{\text{reduce}}^T x$$

so $z$ is $K$-dimensional. For the whole dataset at once, $Z = X U_{\text{reduce}}$.

A small example from the video: suppose PCA found the $z$ direction to be the unit-length vector $(0.71, 0.71)$ (more precisely $0.707\ldots$ in each entry), and one training example is $x = (2, 3)$. Its projection is the dot product:

$$z = (2, 3) \cdot (0.71, 0.71) = 2(0.71) + 3(0.71) = 3.55$$

So this example, originally two numbers, is now represented by the single number $3.55$ — its distance from the origin along the $z$-axis. This is exactly $z = U_{\text{reduce}}^T x$ with $K = 1$.

## More than one principal component

If you want a second axis $z_2$, it is always at 90 degrees to the first. A third axis is at 90 degrees to both the first and the second, and so on. Mathematicians call 90 degrees *perpendicular*, so each new principal component is perpendicular to all the previous ones. With 50 features reduced to three principal components, $z_1$, $z_2$, $z_3$ are mutually perpendicular directions, which is exactly what the first three columns of $U$ give you.

## Choosing $K$: variance retained

How many components should you keep? A common criterion is to keep enough components to retain at least 99% of the variance. Using the diagonal entries $S_{11}, S_{22}, \dots$ of $S$ from the SVD, choose the smallest $K$ such that:

$$\frac{\sum_{j=1}^{K} S_{jj}}{\sum_{j=1}^{n} S_{jj}} \geq 0.99$$

Equivalently, the average squared projection error — how far each point moves when projected, $\frac{1}{m}\sum_i \|x^{(i)} - x^{(i)}_{\text{approx}}\|^2$ — should be at most 1% of the total variance $\frac{1}{m}\sum_i \|x^{(i)}\|^2$. In practice you can just try $K = 1, 2, 3, \dots$, compute the ratio each time, and stop at the first $K$ that reaches 0.99. For visualization you would simply fix $K = 2$ or $K = 3$ instead.

The chart below shows how the variance retained grows as $K$ increases, and where a 99% cutoff would land.

![](../Charts/chart-pca-variance.png)

## PCA is not linear regression

These get confused because both draw lines through 2D data, but they are completely different algorithms. Linear regression is supervised: there is a label $y$, and it fits a line so predictions are close to $y$, minimizing the *vertical* distances to the line. The label gets special treatment. PCA has no label at all. All features $x_1, \dots, x_{50}$ are treated equally, and the goal is an axis (or a few axes) such that projecting onto it keeps as much variance as possible — equivalently, the little perpendicular segments from points to the axis are as short as possible. Maximizing the spread of the projections and minimizing those segment lengths turn out to be the same thing.

On some datasets the two lines look similar, on others they are very different: linear regression can only fit a line predicting $y$ from $x$, while PCA picks the direction of greatest spread. Use linear regression to predict a target; use PCA to reduce the number of features, for example to visualize the data.

## Reconstruction: going back from $z$ to $x$

Finally, given just $z$, can you approximately recover the original $x$? Yes — this is called reconstruction. Multiply $z$ by the same unit vector that defined the axis:

$$x_{\text{approx}} = U_{\text{reduce}} \, z$$

For the earlier example, $z = 3.55$ and the axis vector is $(0.71, 0.71)$, so:

$$x_{\text{approx}} = 3.55 \times (0.71, 0.71) = (2.52, 2.52)$$

The original example was $(2, 3)$, so the reconstruction $(2.52, 2.52)$ is close but not exact — the gap between them is exactly that little perpendicular segment from the projection step. One number cannot encode two numbers perfectly, but it gets a reasonable approximation. Note the two formulas are a matched pair: $z = U_{\text{reduce}}^T x$ compresses, $x_{\text{approx}} = U_{\text{reduce}} z$ reconstructs.

To summarize: mean-normalize (and scale if needed), find the principal component directions — the axes of maximum variance, perpendicular to each other — project the data onto them with $z = U_{\text{reduce}}^T x$, and you have a smaller set of numbers that still represents the data well, ready to plot. Next video: doing all of this in code with scikit-learn.

## Try it yourself

1. An example is $x = (4, 1)$ and the principal component direction is $(0.71, 0.71)$. What is $z$, and what is the reconstruction $x_{\text{approx}}$?
2. The SVD gives diagonal values $S = \text{diag}(90, 8, 2)$. What fraction of the variance does $K = 1$ retain, and what is the smallest $K$ that retains at least 99%?

## Links

- Previous: [[13 - Reducing the number of features]]
- Next: [[15 - PCA in code]]
