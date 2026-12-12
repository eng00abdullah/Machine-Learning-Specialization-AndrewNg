# Practice Questions - Week 02

Answer each question first, then open the folded answer to check yourself.

## 1. In the movie example, what do n_u, n_m, r(i,j), and y^(i,j) mean, and what are their values/examples for Alice and Cute Puppies of Love?

> [!note]- Answer
> n_u is the number of users (4: Alice, Bob, Carol, Dave) and n_m is the number of items/movies (5). r(i,j) = 1 if user j has rated movie i and 0 otherwise; y^(i,j) is the rating user j gave movie i, defined only when r(i,j) = 1. Alice is user 1 and Cute Puppies of Love is movie 3; she has not rated it, so r(3,1) = 0 and y^(3,1) does not exist — predicting it is the whole point. By contrast r(1,1) = 1 with y^(1,1) = 5.

## 2. Movie features are x1 = romance, x2 = action. Alice has w = [5, 0], b = 0. Predict her rating for a movie with x = [0.99, 0] and for one with x = [0.1, 1.0]. Why do these make sense?

> [!note]- Answer
> Prediction is w . x + b. First movie: 5 x 0.99 + 0 x 0 = 4.95. Second: 5 x 0.1 + 0 x 1.0 = 0.5. Alice rated the romance movies 5 and the action movies 0, so a model that only cares about the romance feature fits her: near-5 for a very romantic movie, near-0 for an action movie with a little romance. Each user gets their own w and b, like a separate linear regression per user.

## 3. Write the cost for learning all users' w and b when item features x^(i) are given. Why does the sum run only over pairs with r(i,j) = 1, and why can the 1/m^(j) factor be dropped?

> [!note]- Answer
> J = (1/2) sum over (i,j) with r(i,j) = 1 of (w^(j) . x^(i) + b^(j) - y^(i,j))^2, plus (lambda/2) sum over j,k of (w_k^(j))^2. Only rated pairs appear because y^(i,j) does not exist for unrated pairs — there is no observed rating to fit. The 1/m^(j) from the per-user cost is a positive constant for that user's parameters, so removing it scales the cost but does not move the minimizing w and b, which is why the joint cost drops it.

## 4. Alice and Bob have w = [5, 0], Carol and Dave have w = [0, 5], all b = 0. Love at Last was rated 5, 5, 0, 0. What feature vector x^(1) fits, and what does this show about collaborative filtering?

> [!note]- Answer
> x^(1) = [1, 0]: Alice and Bob predict 5 x 1 + 0 x 0 = 5, Carol and Dave predict 0 x 1 + 5 x 0 = 0, matching all four ratings. It shows item features can be inferred from ratings: because several users rated the same movie, their w vectors pin down what x must look like. With a single user this would be impossible, which is why ordinary linear regression cannot invent its own features but collaborative filtering can.

## 5. Write the full collaborative filtering cost J(w, b, x). Which parameters are learned, how are they initialized, and how is the cost minimized?

> [!note]- Answer
> J(w,b,x) = (1/2) sum over rated pairs (w^(j) . x^(i) + b^(j) - y^(i,j))^2 + (lambda/2) sum of (w_k^(j))^2 + (lambda/2) sum of (x_k^(i))^2. All three sets are parameters: user weights w, user biases b, and item features x. Initialize x and w to small random values (zeros would keep everything symmetric and stuck). Minimize jointly with gradient descent or Adam, updating w, b, and x together; the learned features need not mean anything nameable like romance or action.

## 6. How does the model change when labels are binary (favs, likes, clicks) instead of star ratings?

> [!note]- Answer
> y^(i,j) is now 0 or 1, so switch from linear to logistic regression: predict P(y^(i,j) = 1) = g(w^(j) . x^(i) + b^(j)) with g(z) = 1/(1 + e^(-z)), and replace the squared error with the logistic (cross-entropy) loss summed over observed pairs. The regularization terms on w and x stay, x is still learned, and recommendations are the items with the highest predicted probability of a like/click.

## 7. Eve is a new user who has rated nothing. Without mean normalization, what does collaborative filtering predict for her and why? How does mean normalization fix it, using the example movie means?

> [!note]- Answer
> Eve's w and b appear only in the regularization term (she has no ratings in the error term), so they are driven to w = [0, 0], b = 0, and every prediction w . x + b = 0 stars — useless. Mean normalization subtracts each movie's average rating mu_i during training and adds it back at prediction: prediction = w . x + b + mu_i. With mu = [2.5, 2.5, 2, 2.25, 1.25], Eve is predicted those averages, so the most popular movies get recommended first.

## 8. A movie's observed ratings are 5, 5, 0, 0. Compute mu_i and the mean-normalized ratings. A trained model gives w . x + b = 1.5 for some user on this movie; what is the final prediction?

> [!note]- Answer
> mu_i = (5 + 5 + 0 + 0)/4 = 2.5. Normalized ratings: 5 - 2.5 = 2.5, 2.5, 0 - 2.5 = -2.5, -2.5. The model was trained to predict normalized ratings, so add mu_i back: 1.5 + 2.5 = 4.0 stars.

## 9. Why can't collaborative filtering in TensorFlow use Dense layers with model.compile/model.fit, and what do you do instead? Name the pieces.

> [!note]- Answer
> The cost J(X, W, b) is a custom function of three parameter sets summed over rated pairs; it does not decompose into standard neural network layers with inputs and labels. Instead: declare X, W, b as tf.Variable, compute J inside a tf.GradientTape, get gradients with tape.gradient (autodiff — no hand-derived derivatives), and apply them with an optimizer such as tf.keras.optimizers.Adam for e.g. 200 iterations. The lab runs this on the real MovieLens dataset.

## 10. After training, how do you find movies related to a movie i that a user liked? Give the formula and one caveat.

> [!note]- Answer
> Compare learned feature vectors: related items are those minimizing ||x^(k) - x^(i)||^2 over k != i; take the smallest few. Caveat: this only works for items that have learned features, i.e. items with enough ratings — a brand-new item has no meaningful x^(i) yet (the cold-start problem), and the features are only as good as the rating data behind them.

## 11. Contrast collaborative filtering and content-based filtering, especially for a brand-new item and a brand-new user.

> [!note]- Answer
> Collaborative filtering learns item features x^(i) and user parameters w^(j) purely from ratings, no feature engineering needed — but a new item with no ratings has no x^(i) and a new user has no w, so both are cold-start problems. Content-based filtering computes representations from given features (item genre/cast, user age/tastes), so a new item or user is fine as long as their features are known; the price is you must engineer and maintain good features for both sides.

## 12. In deep content-based filtering, what are v_u and v_m, how is the prediction computed, and what two implementation details did the TensorFlow video add?

> [!note]- Answer
> A user network maps user features to a vector v_u and an item network maps item features to v_m of the same dimension (32 in the lab). Predicted rating = v_u . v_m, trained jointly with squared-error (or logistic) cost on observed ratings. Implementation details: each tower is a Sequential stack of Dense layers with ReLU hidden units and a final 32-unit layer; v_u and v_m are normalized to unit length with l2_normalize (works a bit better); the dot product uses a Keras Dot layer. Precomputing v_m for all items makes scoring fast.

## 13. Your catalogue has 10 million items. Why not score all of them with the ranking model for each user, and what is the retrieval + ranking design? What can go wrong?

> [!note]- Answer
> Running a large network 10 million times per user request is far too slow/expensive. Instead, retrieval first generates a candidate set of maybe ~1000 plausible items with cheap methods (similar to liked items, popular in browsed categories), then ranking scores only those candidates with the full model and shows the top few. The failure mode: retrieval is a hard filter — any great item it misses can never be recommended, so retrieval must be broad as well as fast.

## 14. (Optional PCA) State the PCA algorithm steps, the formula for z^(i), how K is chosen with the 99% rule, and one thing PCA should not be used for.

> [!note]- Answer
> Mean-normalize (and feature-scale if needed); compute covariance Sigma = (1/m) sum x^(i) (x^(i))^T; SVD gives [U, S, V] with principal components as columns of U; take the first K columns as U_reduce and project z^(i) = U_reduce^T x^(i); reconstruct approximately as U_reduce z^(i). Choose the smallest K with (sum of top-K S_kk)/(sum of all S_kk) >= 0.99, i.e. at least 99% of variance retained (equivalently projection error ratio <= 0.01). Do not use PCA to prevent overfitting — regularization does that better; try learning without PCA first and add it for speed or visualization only if needed.
