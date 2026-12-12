# Mean normalization

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 5 of 15 (9 min) — Arabic version: [[05 - Mean normalization - عربي]]

## The problem: a brand new user

In Course 1, feature normalization helped linear regression run faster. For recommender systems with star ratings, a related trick called mean normalization makes the algorithm run a bit more efficiently and, more importantly, behave much better for new users.

To see why, add a fifth user, Eve, who has not rated any movies yet — her whole column is question marks. Train collaborative filtering on this data and think about what happens to Eve's parameters $w^{(5)}$ and $b^{(5)}$.

Eve has no ratings, so her parameters never appear in the squared-error term of the cost. The only place $w^{(5)}$ shows up is the regularization term, which pushes it toward zero. So the algorithm ends up with $w^{(5)} = [0, 0]$, and since $b^{(5)}$ is not regularized but typically initialized at 0, it stays $b^{(5)} = 0$ too.

Then every prediction for Eve is

$$w^{(5)} \cdot x^{(i)} + b^{(5)} = 0$$

The system predicts she will rate every movie 0 stars, just because she has not rated anything yet. That is not helpful at all — we have no information about Eve, so a sensible guess would be something like the average rating each movie received from other users.

## How mean normalization works

Write the ratings as a matrix (movies as rows, users as columns, question marks for missing). For each movie $i$, compute the average of the ratings it actually received, and collect these averages into a vector $\mu$:

- Movie 1 (Love at Last): ratings 5, 5, 0, 0, so $\mu_1 = 2.5$
- Movie 2 (Romance Forever): ratings 5 and 0, so $\mu_2 = 2.5$
- Movie 3 (Cute Puppies of Love): ratings 4 and 0, so $\mu_3 = 2$
- Movie 4 (Nonstop Car Chases): average $\mu_4 = 2.25$
- Movie 5 (Swords vs Karate): average $\mu_5 = 1.25$

So $\mu = [2.5,\ 2.5,\ 2,\ 2.25,\ 1.25]$. Note each average is only over the users who rated that movie.

Then subtract the movie's mean from every rating of that movie. For example, a 5-star rating on movie 1 becomes $5 - 2.5 = 2.5$, and a 0-star rating on movie 4 becomes $0 - 2.25 = -2.25$. These shifted values become the new $y^{(i,j)}$ that the algorithm trains on — we pretend users gave these adjusted ratings, which can now be negative, and each movie's ratings have mean zero.

The chart below shows each movie's average rating being subtracted from its ratings.

![](../Charts/chart-mean-normalization.png)

Train collaborative filtering on the normalized ratings exactly as before, learning $w^{(j)}$, $b^{(j)}$ and $x^{(i)}$. But because we subtracted $\mu_i$ at the start, we have to add it back when predicting an actual star rating:

$$\text{predicted rating for user } j \text{ on movie } i = w^{(j)} \cdot x^{(i)} + b^{(j)} + \mu_i$$

## What this does for Eve

Eve still ends up with $w^{(5)} = [0, 0]$ and $b^{(5)} = 0$, for the same regularization reason as before. But now her predicted rating for movie 1 is

$$w^{(5)} \cdot x^{(1)} + b^{(5)} + \mu_1 = 0 + 0 + 2.5 = 2.5$$

That is much more reasonable. In general, a new user with no ratings gets predictions equal to each movie's average rating from other users, instead of 0 stars for everything. The same benefit applies, to a lesser degree, to users who have rated only a very small number of movies: their predictions start from the movie averages and adjust from there.

Normalizing each movie's ratings to zero mean also makes the optimization run a little faster, similar to feature normalization in linear regression. But the better predictions for new users are the main win.

## Rows vs columns

In this example we normalized the rows of the ratings matrix (one mean per movie). The alternative is normalizing the columns (one mean per user), which would help with a brand new movie that nobody has rated yet. That case matters less in practice: if a movie is brand new and you know nothing about it, you probably should not show it to many users initially anyway. A new user, on the other hand, immediately needs sensible recommendations. So normalizing the rows is the standard choice, and it is what to use in this week's practice lab.

Next video: implementing collaborative filtering in TensorFlow.

## Try it yourself

1. A new user with no ratings joins. Using $\mu = [2.5, 2.5, 2, 2.25, 1.25]$, what rating does the system predict for them on Swords vs Karate, and which movie gets recommended to them first?
2. Alice rated Love at Last 5 stars and Nonstop Car Chases 0 stars. What are these two ratings after mean normalization?

## Links

- Previous: [[04 - Binary labels favs likes and clicks]]
- Next: [[06 - TensorFlow implementation of collaborative filtering]]
