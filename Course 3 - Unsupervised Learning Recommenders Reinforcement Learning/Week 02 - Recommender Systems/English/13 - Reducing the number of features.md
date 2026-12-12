# Reducing the number of features

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 13 of 15 (12 min, optional) — Arabic version: [[13 - Reducing the number of features - عربي]]

These last optional videos cover an unsupervised learning algorithm called principal components analysis, or PCA. Its most common use is visualization: if your dataset has 10, 50, or even thousands of features, you cannot plot it. PCA reduces the number of features down to two or three so that you can draw the data and actually look at it, which data scientists do all the time to figure out what might be going on.

## A running example: cars

Say you have data on passenger cars, with features like length, width, wheel diameter, and height. Start with just two features: $x_1$ is the length of the car and $x_2$ is its width. Width does not vary much — road lanes constrain it, and in the US most cars are about 1.8 meters wide, just under six feet. So a plot of length against width would show $x_1$ spread out a lot and $x_2$ barely moving. If you had to keep only one feature, keeping $x_1$ and dropping $x_2$ loses very little, and PCA applied to this data would more or less make that choice automatically.

Same story if $x_2$ is the wheel diameter instead: it varies a little, but again $x_1$ carries most of the variation, and reducing to just $x_1$ is a reasonable summary.

## When both features matter: a new axis

Now let $x_1$ be length and $x_2$ be height. Both vary a lot: bigger cars tend to be longer *and* taller, smaller cars shorter and lower. Dropping either feature throws away real information.

The trick is that we are not limited to the $x_1$ axis or the $x_2$ axis. We can invent a new axis, call it the $z$-axis, drawn diagonally through the plot. This $z$-axis is not sticking out of the page in a third dimension — it lies flat in the same plane, as a combination of $x_1$ and $x_2$. A car's coordinate on $x_1$ tells you its length and its coordinate on $x_2$ tells you its height; its coordinate on the $z$-axis, the distance along that diagonal, tells you roughly the overall size of the car.

The chart below shows this idea: 2D points projected onto a single diagonal line, so one number per point replaces the original two.

![](../Charts/chart-pca-projection.png)

That is the core idea of PCA: find one or more new axes such that measuring each example's coordinates on the new axes still captures most of the useful information, but with fewer numbers. Here two numbers (length, height) became one number (roughly, size).

## From 2D examples to real data

In practice PCA is usually reducing something like 10, 20, 50, or thousands of features down to two or three, so the data can be plotted in 2D or 3D. The examples here stay in 2D or 3D only because that is what fits on a screen.

One 3D example: imagine a dataset you can rotate on screen. From some angles you notice the points are not really filling 3D space — they lie on a thin, almost flat surface, like a pancake sitting in 3D space. PCA can replace the three features $x_1, x_2, x_3$ with two numbers, $z_1$ and $z_2$, and then you can plot the data on those axes, for example on paper where you cannot rotate anything.

## Example: countries

Suppose each country has 50 features: total GDP, per-capita GDP, Human Development Index (a measure of overall progress based on things like lifespan and education), life expectancy, and so on. Fifty-dimensional data cannot be plotted on a 2D monitor. PCA compresses those 50 features into two, $z_1$ and $z_2$, and then each country becomes one point on a 2D plot.

You might find that $z_1$ roughly corresponds to how big the country is and its total GDP, since larger countries have more people and a bigger economy, while $z_2$ roughly corresponds to per-person GDP. The United States, large with high per-person activity, would sit up and to the right. Singapore, small but with high per-person activity, would have a lower $z_1$ but still a high $z_2$. Other countries land in the remaining corners: small with low per-person activity, or large with low per-person activity.

Whenever you get a new dataset, visualizing it is one of the first things worth doing — it helps you understand what the data looks like and sometimes reveals something unexpected going on. PCA is the standard tool for taking high-dimensional data down to two or three dimensions so you can do that. The next video looks at how the algorithm actually picks the new axes.

## Try it yourself

1. For the length-and-height car data, why is keeping only $x_1$ (or only $x_2$) a worse summary than using the diagonal $z$-axis?
2. A dataset has 50 features per country. After PCA to $z_1$ and $z_2$, how many numbers describe each country, and what might those two numbers roughly mean?

## Links

- Previous: [[12 - TensorFlow implementation of content-based filtering]]
- Next: [[14 - PCA algorithm]]
