# Cheat Sheet - Week 02: Recommender Systems

Course: Unsupervised Learning, Recommenders, Reinforcement Learning (Andrew Ng, Coursera)

## The problem and notation

A recommender system predicts how a user would rate items they have not rated yet, then recommends the items with the highest predicted ratings. Running example: 4 users (Alice, Bob, Carol, Dave) rating 5 movies from 0 to 5 stars, with some entries missing.

- $n_u$ = number of users (4), $n_m$ = number of items/movies (5).
- $r(i,j) = 1$ if user $j$ has rated movie $i$, else $0$.
- $y^{(i,j)}$ = rating user $j$ gave movie $i$ (only defined when $r(i,j) = 1$).
- $m^{(j)}$ = number of movies user $j$ has rated.

## If you had per-item features

Suppose each movie has features $x^{(i)}$ (e.g. $x_1$ = how romantic, $x_2$ = how much action; Love at Last is $[0.9, 0]$, Nonstop Car Chases is $[0.1, 1.0]$). Predict user $j$'s rating of movie $i$ like linear regression, with separate parameters per user:

$$\hat{y}^{(i,j)} = w^{(j)} \cdot x^{(i)} + b^{(j)}$$

Alice with $w^{(1)} = [5, 0]$, $b^{(1)} = 0$ predicts Cute Puppies of Love ($x = [0.99, 0]$) at $4.95$. Learn all users' parameters by minimizing, summed over all users and only over rated pairs:

$$J = \frac{1}{2} \sum_{(i,j):\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j=1}^{n_u} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

(The $1/m^{(j)}$ normalization can be dropped; it is a constant and does not change the optimum.)

## Collaborative filtering: learn the features too

Usually you do not have good item features. Collaborative filtering learns them: $x^{(i)}$ becomes a parameter, learned from the ratings themselves, because many users rated the same movie. If Alice and Bob have $w = [5, 0]$ and Carol and Dave have $w = [0, 5]$, then Love at Last (rated 5, 5, 0, 0) must have $x^{(1)} \approx [1, 0]$.

One joint cost over $w$, $b$, and $x$ — the squared-error term is the same sum over rated pairs, plus regularization on both $w$ and $x$:

$$J(w, b, x) = \frac{1}{2} \sum_{(i,j):\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j,k} \left( w_k^{(j)} \right)^2 + \frac{\lambda}{2} \sum_{i,k} \left( x_k^{(i)} \right)^2$$

Minimize with gradient descent (or Adam), updating $w^{(j)}$, $b^{(j)}$, and $x^{(i)}$ all together. Initialize $x$, $w$ to small random values (not zeros, or symmetry never breaks). The learned features need not correspond to romance/action or anything nameable.

## Binary labels

For favs/likes/clicks, $y^{(i,j)} \in \{0, 1\}$. Use logistic regression instead: predict

$$P(y^{(i,j)} = 1) = g\left( w^{(j)} \cdot x^{(i)} + b^{(j)} \right), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

and minimize the logistic (cross-entropy) loss over rated pairs, plus the same regularization on $w$ and $x$. Everything else about collaborative filtering stays the same.

## Mean normalization

A new user Eve who rated nothing gets $w^{(5)} = [0, 0]$, $b^{(5)} = 0$ from regularization, so every prediction is 0 — useless. Fix: compute each movie's average observed rating $\mu_i$ (in the example $\mu = [2.5, 2.5, 2, 2.25, 1.25]$), train on $y^{(i,j)} - \mu_i$, and add $\mu_i$ back when predicting:

$$\hat{y}^{(i,j)} = w^{(j)} \cdot x^{(i)} + b^{(j)} + \mu_i$$

Now Eve ($w = 0$, $b = 0$) is predicted the movie averages — a sensible default. It also helps optimization generally.

## TensorFlow implementation

Collaborative filtering does not fit Dense layers + `model.fit`, because the cost is custom. Instead: make $X$, $W$, $b$ `tf.Variable`s, write the cost $J$ inside a `tf.GradientTape`, let autodiff compute the gradients (`tape.gradient`), and apply them with Adam (`tf.keras.optimizers.Adam`), e.g. for 200 iterations. You never derive gradients by hand. The practice lab uses the real MovieLens dataset.

## Finding related items

Once item features $x^{(i)}$ are learned, items similar to movie $i$ are the ones with smallest distance:

$$\left\| x^{(k)} - x^{(i)} \right\|^2$$

Take the $k$ smallest (excluding $i$ itself) — these are your "more like this" recommendations.

## Collaborative vs content-based filtering

| | Collaborative filtering | Content-based filtering |
|---|---|---|
| Item representation | $x^{(i)}$ learned from ratings | computed from item features (genre, cast, ...) |
| User representation | $w^{(j)}$ learned from ratings | computed from user features (age, tastes, ...) |
| New item (cold start) | problem: no ratings, no $x^{(i)}$ | fine, if its features are known |
| New user | problem: no ratings | fine, if user features are known |
| Needs feature engineering | no | yes, for users and items |

## Deep learning for content-based filtering

Two networks (towers): a user network maps user features to a vector $v_u$, an item network maps item features to $v_m$ (same dimension, e.g. 32). Predicted rating is the dot product:

$$\hat{y} = v_u \cdot v_m$$

Train both networks jointly on observed ratings with squared-error (or logistic, for binary labels) cost. In code: two `Sequential` models of Dense layers (ReLU hidden, final layer 32 units), normalize $v_u$ and $v_m$ to unit length (`l2_normalize`, works a bit better), combine with a Keras `Dot` layer, train with MSE. Bonus: precompute $v_m$ for all items once, so scoring a user against the catalogue is just dot products.

## Recommending from a large catalogue

Scoring 10 million items per user with a big network is too slow, so split into two steps:

1. **Retrieval**: generate a candidate set of maybe ~1000 plausible items cheaply (e.g. similar to items the user liked, popular in categories they browse).
2. **Ranking**: run the full model only on those candidates, sort, show the top few.

Retrieval must be fast and broad; ranking can be slower and precise. If retrieval misses an item, ranking can never recommend it.

## Ethical use

Recommenders shape what people see, so: be transparent that recommendations are happening and roughly why; give users control (e.g. "show me less of this"); watch for feedback loops that narrow what a user sees (filter bubbles) or amplify extreme content because engagement is easy to measure; be careful with sensitive categories and vulnerable users; and remember the objective you optimize (clicks, watch time) is a choice with consequences, not a neutral default.

## PCA (optional): reducing the number of features

**Principal component analysis** compresses $n$-dimensional data to $K < n$ dimensions while keeping as much variance as possible. Example uses: 2-D points lying near a line become 1-D; 3-D points near a plane become 2-D; visualization; speeding up learning.

Algorithm:

1. Mean-normalize (and feature-scale if features have very different ranges): $x^{(i)} \leftarrow x^{(i)} - \mu$.
2. Compute the covariance matrix $\Sigma = \frac{1}{m} \sum_i x^{(i)} (x^{(i)})^T$ and its SVD: `[U, S, V] = svd(Sigma)`. Columns of $U$ are the principal components, ordered by importance.
3. Take the first $K$ columns as $U_{reduce}$ ($n \times K$) and project:

$$z^{(i)} = U_{reduce}^T x^{(i)}$$

4. Approximate reconstruction: $x_{approx}^{(i)} = U_{reduce} z^{(i)}$.

Choosing $K$: pick the smallest $K$ that keeps at least 99% of the variance (95% is also common):

$$\frac{\sum_{k=1}^{K} S_{kk}}{\sum_{k=1}^{n} S_{kk}} \ge 0.99$$

Equivalently, average squared projection error over total variation $\le 0.01$. In code: `sklearn.decomposition.PCA(n_components=K)`, or pick $K$ from `explained_variance_ratio_`. Do not use PCA to prevent overfitting — use regularization instead; and try learning without PCA first, add it only if needed (speed/visualization).

## Code check (week02_code.py)

Collaborative filtering from scratch (NumPy, 40 movies x 25 users, 5 features, 439 observed ratings, mean normalization, lambda = 1): cost falls 300.75 -> 57.15 over 3000 epochs; RMSE 0.236 stars on observed ratings and 0.703 stars on the unobserved ones (the real test). PCA via SVD on 500 x 10 data with a true 3-D subspace: variance retained 52.17%, 83.13%, 98.09% for K = 1, 2, 3; smallest K keeping >= 99% is K = 6; K = 3 projection error ratio 0.0191.
