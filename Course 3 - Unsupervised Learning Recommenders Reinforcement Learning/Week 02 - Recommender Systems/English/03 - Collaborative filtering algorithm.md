# Collaborative filtering algorithm

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 3 of 15 (13 min) — Arabic version: [[03 - Collaborative filtering algorithm - عربي]]

## What if we do not have the features?

Last video assumed each movie came with features $x_1$ (romance) and $x_2$ (action), and we learned user parameters $w^{(j)}, b^{(j)}$ by linear regression. Now suppose those feature values are unknown — question marks instead of numbers. Can we learn the features from the ratings data itself?

To see how, imagine we somehow already know the user parameters. Say Alice and Bob both have $w = [5, 0]$, $b = 0$ (they only care about romance), and Carol and Dave both have $w = [0, 5]$, $b = 0$ (they only care about action). We will figure out later where these parameters come from; for now just take them as given. Since all the $b$'s are 0 in this example, I will drop $b$ from the writing for a bit.

Recall the prediction for user $j$ on movie $i$ is $w^{(j)} \cdot x^{(i)} + b^{(j)}$. Look at movie 1, Love at Last. Alice and Bob rated it 5, Carol and Dave rated it 0, so we want:

$$w^{(1)} \cdot x^{(1)} \approx 5, \quad w^{(2)} \cdot x^{(1)} \approx 5, \quad w^{(3)} \cdot x^{(1)} \approx 0, \quad w^{(4)} \cdot x^{(1)} \approx 0$$

What $x^{(1)}$ makes all four true? Try $x^{(1)} = [1, 0]$: then $[5,0] \cdot [1,0] = 5$ for Alice and Bob, and $[0,5] \cdot [1,0] = 0$ for Carol and Dave. Exactly the ratings we observed. So the features $[1, 0]$ — pure romance, no action — are a very reasonable guess for this movie, inferred purely from how the four users rated it.

The same trick works for every movie: given the user parameters, pick features $x^{(i)}$ that make the predicted ratings close to the actual ratings for that movie.

This only works because several users rated the same movie. With a single user, as in ordinary linear regression, there is not enough information to invent the features from scratch. Having many users rate the same items is the key ingredient, and it is where the name collaborative filtering comes from: users collaboratively give a sense of what each item is like, which then helps predict ratings for other users.

## Cost function for learning the features

Given all the user parameters $w^{(1)}, b^{(1)}, \dots, w^{(n_u)}, b^{(n_u)}$, here is a cost for the features $x^{(i)}$ of one specific movie $i$ — squared error over the users who rated it, plus regularization:

$$J(x^{(i)}) = \frac{1}{2} \sum_{j:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{k=1}^{n} \left( x_k^{(i)} \right)^2$$

Minimizing this over $x^{(i)}$ chooses features that best explain the ratings movie $i$ received. To learn the features of all $n_m$ movies, sum over movies:

$$J(x^{(1)}, \dots, x^{(n_m)}) = \frac{1}{2} \sum_{i=1}^{n_m} \sum_{j:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{i=1}^{n_m} \sum_{k=1}^{n} \left( x_k^{(i)} \right)^2$$

This is remarkable compared to most machine learning problems, where features have to be supplied from outside. Here the algorithm learns them.

## Putting the two halves together

So we have two procedures:

- Given features $x$, learn user parameters $w, b$ (last video).
- Given user parameters $w, b$, learn features $x$ (this video).

But we start with neither. The trick is to combine both cost functions into one and minimize over everything at once. Notice the squared-error terms are actually the same sum written two ways: summing over users first and then over movies each user rated, or summing over movies first and then over users who rated each movie. Either way you are adding one term for every (user, movie) pair where a rating exists. So the combined cost is:

$$J(w, b, x) = \frac{1}{2} \sum_{(i,j):\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j=1}^{n_u} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2 + \frac{\lambda}{2} \sum_{i=1}^{n_m} \sum_{k=1}^{n} \left( x_k^{(i)} \right)^2$$

where $w, b$ informally means the parameters of all users and $x$ the features of all movies. The two regularization terms come one from each half: one penalizes large user weights, the other penalizes large feature values.

The chart below shows the idea in feature space: movies end up placed according to their learned features, and each user's $w$ vector points in the direction of the movies they like.

![](../Charts/chart-collaborative-filtering.png)

## Gradient descent on w, b and x together

In linear regression the cost was a function of $w$ and $b$ only, and gradient descent updated those. Here $x$ is also a parameter of the model, so we take partial derivatives with respect to all three sets of parameters and update all of them. Writing $\hat{y}^{(i,j)} = w^{(j)} \cdot x^{(i)} + b^{(j)}$ for the prediction, the gradients are:

$$\frac{\partial J}{\partial w_k^{(j)}} = \sum_{i:\, r(i,j)=1} \left( \hat{y}^{(i,j)} - y^{(i,j)} \right) x_k^{(i)} + \lambda w_k^{(j)}$$

$$\frac{\partial J}{\partial b^{(j)}} = \sum_{i:\, r(i,j)=1} \left( \hat{y}^{(i,j)} - y^{(i,j)} \right)$$

$$\frac{\partial J}{\partial x_k^{(i)}} = \sum_{j:\, r(i,j)=1} \left( \hat{y}^{(i,j)} - y^{(i,j)} \right) w_k^{(j)} + \lambda x_k^{(i)}$$

and the updates are the usual gradient descent steps, for every user $j$, movie $i$ and feature $k$:

$$w_k^{(j)} := w_k^{(j)} - \alpha \frac{\partial J}{\partial w_k^{(j)}}, \qquad b^{(j)} := b^{(j)} - \alpha \frac{\partial J}{\partial b^{(j)}}, \qquad x_k^{(i)} := x_k^{(i)} - \alpha \frac{\partial J}{\partial x_k^{(i)}}$$

Notice the symmetry: the gradient for $w^{(j)}$ involves the movie features $x^{(i)}$, and the gradient for $x^{(i)}$ involves the user weights $w^{(j)}$. Each side learns from the other, which is exactly the collaboration the name refers to. Running this finds good values of $w$, $b$ and $x$ simultaneously, even though we started knowing none of them. Once trained, predict a missing rating with $w^{(j)} \cdot x^{(i)} + b^{(j)}$ and recommend the items with the highest predictions.

One thing to keep in mind: the learned features do not have to correspond to human-interpretable ideas like romance and action. The algorithm just finds some $n$ numbers per movie (and per user) that explain the ratings well.

So far everything used star ratings. But a very common setting is binary labels — the user liked, favourited or clicked an item, or they did not. The next video generalizes the algorithm to that case.

## Try it yourself

1. Suppose $w^{(1)} = [5, 0]$, $w^{(3)} = [0, 5]$ (both with $b = 0$), and a movie was rated 0 by Alice and 5 by Carol. What features $x^{(i)}$ would fit those two ratings?
2. In the combined cost $J(w, b, x)$, why are there two regularization terms instead of one?

## Links

- Previous: [[02 - Using per-item features]]
- Next: [[04 - Binary labels favs likes and clicks]]
