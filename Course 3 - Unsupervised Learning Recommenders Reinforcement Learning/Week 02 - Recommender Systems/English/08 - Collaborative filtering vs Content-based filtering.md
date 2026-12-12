# Collaborative filtering vs Content-based filtering

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 8 of 15 (9 min) — Arabic version: [[08 - Collaborative filtering vs Content-based filtering - عربي]]

This video starts the second type of recommender system, content-based filtering, by contrasting it with collaborative filtering.

## The two approaches

With **collaborative filtering**, you recommend items based on the ratings of users who gave similar ratings to you. A bunch of users rate a bunch of items, and the algorithm figures out how to use that to recommend new items to you.

With **content-based filtering**, you instead recommend based on features of the user and features of the item, looking for a good match between the two. You still have the same rating data — $r(i, j) = 1$ if user $j$ rated item $i$, and $y^{(i,j)}$ is that rating — but now the algorithm also gets to use what you know about the user and the item, which can give better matches than pure collaborative filtering.

The chart below puts the two approaches side by side: ratings from similar users on one side, user features matched against item features on the other.

![](../Charts/chart-collab-vs-content.png)

## Example features

For a movie recommender, user features might include:

- Age of the user.
- Gender, as a one-hot feature (for example male / female / unknown, based on how the user self-identifies), similar to the one-hot features from decision trees.
- Country, also one-hot — with about 200 countries in the world, that is a one-hot feature with about 200 possible values.
- Past behaviour: take the top 1000 movies in the catalogue and make 1000 features saying which of them the user has watched.
- Average rating per genre: of all the romance movies the user rated, what was the average rating? Same for action, and so on for each genre. Note this feature is built from the user's own ratings — that is completely fine; there is nothing wrong with a feature vector that depends on ratings.

Together these make a user feature vector, written $x_u^{(j)}$ for user $j$ (the subscript $u$ stands for user).

Movie features might include the year of the movie, its genre or genres, features capturing what critic reviews say, and again rating-based features such as the movie's average rating — or even the average rating per country or per user demographic. These make a movie feature vector $x_m^{(i)}$ for movie $i$ (subscript $m$ for movie).

The two feature vectors do not need to be the same size. The user features could be, say, 1500 numbers while the movie features are only 50 numbers. That is fine.

## From features to a match: $v_u$ and $v_m$

Previously we predicted user $j$'s rating of movie $i$ as $w^{(j)} \cdot x^{(i)} + b^{(j)}$. For content-based filtering, drop the $b^{(j)}$ term (it turns out this does not hurt performance) and change notation:

- $v_u^{(j)}$: a vector computed from the features of user $j$, meant to capture that user's preferences.
- $v_m^{(i)}$: a vector computed from the features of movie $i$.

The predicted rating is then just the dot product:

$$\hat{y}^{(i,j)} = v_u^{(j)} \cdot v_m^{(i)}$$

To see what a good choice of these vectors could look like, imagine $v_u$ starts with numbers like $4.9, 0.1, \dots$ where the first number captures how much the user likes romance and the second how much they like action, while $v_m$ starts with $4.5, 0.2, \dots$ capturing how much of a romance movie and how much of an action movie this is. The dot product multiplies the two lists element-wise and adds everything up, which gives a sense of how much this user will like this movie: a romance lover matched with a romance movie gives a large product in the first coordinate.

One important constraint: while $x_u$ and $x_m$ can have very different lengths, $v_u$ and $v_m$ must have exactly the same dimension, because you cannot take a dot product of vectors of different sizes. They might both be, say, 32 numbers long.

So the whole problem becomes: given user features $x_u^{(j)}$, how do we compute the compact preference vector $v_u^{(j)}$, and given movie features $x_m^{(i)}$, how do we compute $v_m^{(i)}$? That is what the next video answers, using neural networks.

## Try it yourself

1. A user vector is $v_u = (4.9, 0.1)$ and a movie vector is $v_m = (4.5, 0.2)$. What is the predicted rating $v_u \cdot v_m$? What would happen to the prediction for an action movie with $v_m = (0.2, 4.5)$?
2. Why can $x_u$ have 1500 features while $x_m$ has only 50, but $v_u$ and $v_m$ must both have the same length, say 32?

## Links

- Previous: [[07 - Finding related items]]
- Next: [[09 - Deep learning for content-based filtering]]
