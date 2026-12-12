# PCA in code

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 15 of 15 (11 min, optional) — Arabic version: [[15 - PCA in code - عربي]]

This video shows how to run PCA with the scikit-learn library. The overall flow is: scale the features if needed, `fit` PCA to find the new axes, check how much variance they explain, then `transform` the data onto those axes.

## The steps

1. **Feature scaling (if needed).** If your features take very different ranges of values, scale them to comparable ranges first. With the countries data, GDP can be in trillions of dollars while other features are under 100, and without scaling PCA would have trouble finding good axes.
2. **Fit.** Run PCA's `fit` method to find two or three new axes, $z_1, z_2$ (and maybe $z_3$), assuming you want to visualize in 2D or 3D. You can ask for more components if your application needs them; it just gets harder to plot. Note that `fit` does mean normalization for you automatically — it subtracts each feature's mean — so you do not need to do that step separately. These new axes are the principal components: $z_1$ the first, $z_2$ the second, $z_3$ the third.
3. **Check the explained variance.** Look at how much of the variance each principal component explains, using `explained_variance_ratio_`. This tells you whether projecting onto these axes keeps most of the variability, i.e. most of the information, in the original data.
4. **Transform.** Use the `transform` method to project the data onto the new axes. Each training example is then just two or three numbers, ready to plot.

## A concrete example: 2D down to 1D

Take a dataset `X` with six examples, each with two features $x_1, x_2$. To reduce it to one number $z$, ask PCA for a single principal component and fit it:

```python
from sklearn.decomposition import PCA

pca_1 = PCA(n_components=1)
pca_1.fit(X)
print(pca_1.explained_variance_ratio_)   # [0.992]

Z = pca_1.transform(X)   # six numbers, one per example
```

The explained variance ratio is $0.992$: this one axis captures 99.2% of the variability in the original dataset, so reducing to one dimension loses very little. The `transform` output is an array of six numbers. For example, the first training example, $(1, 1)$, projects to $z = 1.383$ — its distance from the origin along the new axis is about 1.38, and that single number now represents the example. After transforming, all six examples lie on that one line, the $z$-axis.

The chart below shows the idea behind choosing how many components to keep: the singular values from the SVD, and how the variance retained climbs toward 100% as $K$ grows.

![](../Charts/chart-pca-code.png)

## What if you ask for two components?

Same code with `n_components=2`. This is not useful for visualization — you start 2D and end 2D — but it shows how the pieces fit together:

```python
pca_2 = PCA(n_components=2)
pca_2.fit(X)
print(pca_2.explained_variance_ratio_)   # [0.992, 0.008]

Z = pca_2.transform(X)   # two numbers per example
```

Now $z_1$ still explains 99.2% of the variance and $z_2$ explains the remaining 0.8%. Together they add up to 1, i.e. 100% of the variance, because two axes can describe 2D data completely. Transforming gives two numbers per example: the first example $(1, 1)$ maps to about $1.38$ on the $z_1$ axis and $0.29$ on the $z_2$ axis. If you reconstructed the original data from these two numbers, you would get back exactly the original dataset — there is no approximation when you keep as many components as you started with dimensions. The optional lab lets you play with this and vary the parameters yourself.

## Advice on when to use PCA

The main use today is visualization: reduce the data to two or three numbers and plot it, like the countries example. Two older uses are much less common now:

- **Data compression.** If you have 50 features per car and storage or network transmission is expensive, you could reduce to, say, 10 principal components — one fifth of the storage and transmission cost, even though you cannot visualize 10-dimensional data. This mattered more 10–20 years ago; modern storage and networking handle large datasets fine.
- **Speeding up supervised learning.** With 1000 features, a supervised algorithm might run slowly, so people used to reduce to 100 features with PCA first. That helped older algorithms like support vector machines, but with modern methods like deep learning it usually does not help much — and PCA itself costs computation. It is now more common to feed the high-dimensional data straight into the neural network.

So: reach for PCA when you get a new dataset and want to see it. Reducing to two or three dimensions and plotting often gives real insight into what is going on.

## Try it yourself

1. `explained_variance_ratio_` comes back as `[0.992]` for one component. In plain words, what does that number tell you, and is one component enough here?
2. You fit PCA with `n_components=2` on 2D data and reconstruct. Why do you get the original data back exactly, and why is this still not useful for visualization?

## Links

- Previous: [[14 - PCA algorithm]]
