# Deep learning for content-based filtering

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 9 of 15 (9 min) — Arabic version: [[09 - Deep learning for content-based filtering - عربي]]

A good way to build a content-based filtering algorithm is with deep learning — this is how many important commercial, state-of-the-art content-based systems are built today. The setup from the last video: from user features we need to compute $v_u$, and from movie features we need to compute $v_m$, so that their dot product predicts the rating.

## Two networks ("towers")

Use one neural network for the user and one for the movie:

- The **user network** takes the user features $x_u$ (age, gender, country, and so on) as input, passes them through a few dense layers, and outputs $v_u$. Notice the output layer has 32 units, so $v_u$ is a list of 32 numbers — unlike most networks we have seen, the final layer is not a single unit.
- The **movie network** takes the movie features $x_m$ (year of release, the stars, and so on) and outputs $v_m$, also 32 numbers.

The predicted rating of user $j$ on movie $i$ is then

$$\hat{y}^{(i,j)} = v_u^{(j)} \cdot v_m^{(i)}$$

The two networks do not need the same architecture: they can have different numbers of hidden layers and different numbers of units per layer. Only the output layers must match in size, since the dot product needs $v_u$ and $v_m$ to have the same dimension.

So far we have been predicting a star rating (1–5 or 0–5). If instead the labels are binary — $y$ says whether the user liked or favourited the item — apply the sigmoid function to the dot product and read the result as a probability:

$$P\left(y^{(i,j)} = 1\right) = g\left(v_u^{(j)} \cdot v_m^{(i)}\right)$$

You can also draw the two networks together as if they were one big network: user network on top producing $v_u$, movie network below producing $v_m$, and a dot product at the end giving the prediction.

The chart below shows this two-tower setup, with the user tower producing $v_u$, the item tower producing $v_m$, and the dot product of the two giving the predicted rating.

![](../Charts/chart-content-towers.png)

## Training: one cost for both networks

This model has a lot of parameters — all the usual weights and biases of both networks. They are trained with a cost function very similar to the collaborative filtering one. Over all user–movie pairs where you actually have a label, that is where $r(i, j) = 1$, add up the squared error between the prediction and the true rating:

$$J = \sum_{(i,j):\, r(i,j) = 1} \left( v_u^{(j)} \cdot v_m^{(i)} - y^{(i,j)} \right)^2$$

(plus the usual neural network regularization term if you want to encourage the parameters to stay small).

The key point: there is no separate training procedure for the user network and the movie network. This single cost judges both networks together by how well $v_u \cdot v_m$ predicts $y^{(i,j)}$, and gradient descent (or another optimizer) tunes all the parameters of both networks at once to make $J$ as small as possible. Different parameters give different $v_u$ and $v_m$ vectors; training searches for the parameters whose vectors make the predictions accurate.

This is also a nice example of a general strength of neural networks mentioned earlier with decision trees: it is easy to take multiple neural networks and put them together to work in concert as a larger system. Here the user network and movie network are combined, with the inner product of their outputs as the prediction, giving a more complex and quite powerful architecture.

## Finding similar items, and pre-computing

After training, $v_m^{(i)}$ is a 32-number vector describing movie $i$, so you can find similar movies the same way as with collaborative filtering features: look for movies $k$ where the squared distance $\| v_m^{(k)} - v_m^{(i)} \|^2$ is small.

Better still, this can be pre-computed ahead of time. Run a compute server overnight over the whole catalogue and, for every movie, work out its 10 or 20 most similar movies. Then when a user browses a movie tomorrow, the similar items are already sitting there ready to show. Being able to pre-compute this turns out to matter a lot when scaling to a very large catalogue, which is the next video.

## Two practical notes

First, feature engineering matters: in practice, developers often spend a lot of time carefully designing the features that feed into these content-based algorithms, and if you build one commercially it is worth that effort.

Second, a limitation: as described, this can be computationally very expensive if the catalogue is huge, because naively you would run the network for every item to find the best ones. The next video shows how to make it scale to very large catalogues.

## Try it yourself

1. The user network outputs 32 numbers and the movie network outputs 32 numbers. Could the user network have 3 hidden layers while the movie network has 2? What is the one thing that must match between them, and why?
2. For binary labels (liked / not liked), how does the prediction change compared with predicting a star rating? Write the formula.

## Links

- Previous: [[08 - Collaborative filtering vs Content-based filtering]]
- Next: [[10 - Recommending from a large catalogue]]
