# Using per-item features

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 2 of 15 (10 min) — Arabic version: [[02 - Using per-item features - عربي]]

## Adding features for each movie

Start with the same data as last time: four users who rated some of the five movies. Now suppose we also have features describing each movie. Here there are two features: $x_1$ says how much of a romance movie it is, and $x_2$ says how much of an action movie it is.

For example, Love at Last is very romantic and not action at all, so its features are $x^{(1)} = [0.9, 0]$. Nonstop Car Chases has a little romance and a lot of action, so its features are $[0.1, 1.0]$. Cute Puppies of Love is almost pure romance: $x^{(3)} = [0.99, 0]$.

Notation so far: $n_u = 4$ users, $n_m = 5$ movies, and now $n = 2$ features per movie.

The chart below plots the movies in this two-feature space, romance on one axis and action on the other.

![](../Charts/chart-per-item-features.png)

## Predicting one user's ratings

Take Alice (user 1). Predict her rating of movie $i$ with a linear model, just like linear regression:

$$\text{predicted rating} = w^{(1)} \cdot x^{(i)} + b^{(1)}$$

Suppose $w^{(1)} = [5, 0]$ and $b^{(1)} = 0$. Then for Cute Puppies of Love, which Alice has not rated:

$$w^{(1)} \cdot x^{(3)} + b^{(1)} = 5(0.99) + 0(0) + 0 = 4.95$$

That looks right: Alice gave 5 stars to the two romance movies and 0 to the action movies, so predicting about 4.95 for another romance movie is very plausible. Her parameters say, in effect, "I care about romance with weight 5 and about action with weight 0."

Each user gets their own parameters. In general, user $j$'s predicted rating for movie $i$ is

$$w^{(j)} \cdot x^{(i)} + b^{(j)}$$

So this is like fitting a separate linear regression model for each of the $n_u$ users, all using the same movie features $x^{(i)}$.

## Cost function for one user

Recall $r(i,j) = 1$ if user $j$ rated movie $i$, and $y^{(i,j)}$ is that rating. One more piece of notation: $m^{(j)}$ is the number of movies user $j$ has rated.

To learn $w^{(j)}$ and $b^{(j)}$ for a single user $j$, use squared error, summed only over the movies that user actually rated, plus a regularization term:

$$J(w^{(j)}, b^{(j)}) = \frac{1}{2m^{(j)}} \sum_{i:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2m^{(j)}} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

This is the usual linear regression cost with $m^{(j)}$ training examples: average squared error between prediction and actual rating, plus $\lambda$ times the sum of squared weights to prevent overfitting. Note $n$ is both the number of features in $x^{(i)}$ and the number of entries in $w^{(j)}$.

One simplification: $m^{(j)}$ is just a constant scaling the whole cost, so dropping the division by $m^{(j)}$ does not change which $w^{(j)}$ and $b^{(j)}$ minimize it. For recommender systems it is more convenient to write the cost without it:

$$J(w^{(j)}, b^{(j)}) = \frac{1}{2} \sum_{i:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

## Cost function for all users

To learn the parameters of every user — $w^{(1)}, b^{(1)}, w^{(2)}, b^{(2)}, \dots, w^{(n_u)}, b^{(n_u)}$ — just add up the per-user costs over all users:

$$J(w^{(1)}, b^{(1)}, \dots, w^{(n_u)}, b^{(n_u)}) = \frac{1}{2} \sum_{j=1}^{n_u} \sum_{i:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j=1}^{n_u} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

Minimize this with gradient descent (or another optimizer) and you get parameters that predict ratings for all users. The prediction $w^{(j)} \cdot x^{(i)} + b^{(j)}$ plays the role that $f(x)$ played in linear regression — except now there is one model per user.

## The catch

All of this assumed we already have good features $x_1$ and $x_2$ for every movie. Where would those come from in practice? For a huge catalogue, hand-labelling how romantic or action-packed every movie is would be painful, and two features would not capture much anyway. The next video modifies the algorithm so it can learn the features from the ratings themselves.

## Try it yourself

1. Carol loves action and dislikes romance. What $w^{(3)}$ and $b^{(3)}$ would roughly fit her ratings, and what would they predict for Nonstop Car Chases with features $[0.1, 1.0]$?
2. Why does the cost sum only over $i$ with $r(i,j) = 1$ instead of over all $n_m$ movies?

## Links

- Previous: [[01 - Making recommendations]]
- Next: [[03 - Collaborative filtering algorithm]]
