# Practice Questions - Week 01

Answer each question first, then open the folded answer to check yourself.

## 1. This course covers unsupervised learning, recommender systems, and reinforcement learning. How does clustering differ from the supervised binary classification of the earlier courses, and name two uses of clustering.

> [!note]- Answer
> In supervised binary classification each training example has features x and a label y, and the algorithm learns to predict y. In clustering there are no labels at all; the algorithm looks at the features alone and groups points that seem similar. Uses from the videos: grouping news stories by topic, segmenting customers for marketing, grouping genes, and compressing images by grouping pixel colours. Week 1 is clustering plus anomaly detection; recommenders come in Week 2 and reinforcement learning in Week 3.

## 2. K-means with K = 2 has centroids at (0, 0) and (10, 0). Which cluster does the point (2, 3) join in the assign step? Show the squared distances.

> [!note]- Answer
> Squared distance to (0, 0) is 2^2 + 3^2 = 13. Squared distance to (10, 0) is (2 - 10)^2 + 3^2 = 64 + 9 = 73. Since 13 < 73, the point joins cluster 1, the one centred at (0, 0). The assign step always picks the closest centroid.

## 3. Write the two K-means steps using c^(i) and mu_k. A cluster ends up with points (0, 0), (2, 2), and (4, 4) — where does its centroid move? What usually happens to a cluster with no points?

> [!note]- Answer
> Assign: for each i, set c^(i) to the k minimising ||x^(i) - mu_k||^2. Move: for each k, set mu_k to the mean of the points with c^(i) = k. Here the mean is ((0 + 2 + 4)/3, (0 + 2 + 4)/3) = (2, 2), so the centroid moves to (2, 2). An empty cluster is usually dropped, leaving K - 1 clusters; occasionally its centroid is re-initialised at random instead.

## 4. Two points sit at 1 and 11 in one cluster, with the centroid at 2. Compute the distortion J, then recompute it after the centroid moves to the mean. Why does this show the move step is sensible?

> [!note]- Answer
> J is the average squared distance to the assigned centroid. With the centroid at 2: J = (1/2)[(1 - 2)^2 + (11 - 2)^2] = (1/2)(1 + 81) = 41. The mean of the points is (1 + 11)/2 = 6, and with the centroid at 6: J = (1/2)[5^2 + 5^2] = 25. Moving to the mean lowered J from 41 to 25, and in fact the mean is the centroid position that minimises J for fixed assignments.

## 5. Why can two runs of K-means on the same data give different clusterings, and what do you do about it? Give the typical number of restarts and the selection rule.

> [!note]- Answer
> The initial centroids are chosen at random (K training examples picked at random), and K-means only guarantees a local optimum of the distortion J, so different starts can settle into different clusterings with different J. The fix is random restarts: run K-means many times, typically 50 to 1000 restarts (fewer when K is large), and keep the run with the lowest distortion J.

## 6. How does the elbow method try to choose K, why does it often fail, and what alternative did the t-shirt sizing example suggest? Compare K = 3 with K = 5 there.

> [!note]- Answer
> Plot distortion J against K; J always falls as K grows, but a sharp bend (elbow) suggests extra clusters beyond that point add little. It often fails because the curve frequently bends gradually with no clear elbow. The alternative is to choose K by the downstream purpose: K = 3 sizes (S/M/L) are cheaper to make and stock but fit customers worse, while K = 5 (XS/S/M/L/XL) fits better at higher manufacturing and inventory cost. Pick whichever trade-off serves the business.

## 7. What is density estimation in anomaly detection, and what is the exact rule using epsilon for flagging a new example? Name two applications.

> [!note]- Answer
> Density estimation means learning a model p(x) of where normal examples concentrate, mostly from normal data. For a new example, flag it as an anomaly if p(x_test) < epsilon, where epsilon is a small threshold; if p(x_test) >= epsilon it looks normal. Applications: fraud detection, spotting manufacturing defects, and monitoring computers in a data centre for unusual behaviour.

## 8. Write the Gaussian formula p(x; mu, sigma^2) and the estimation formulas for mu and sigma^2. Estimate both from the values 2, 4, 6.

> [!note]- Answer
> p(x) = [1 / (sqrt(2 pi) sigma)] exp(-(x - mu)^2 / (2 sigma^2)). Estimates use 1/m: mu = (1/m) sum x^(i) and sigma^2 = (1/m) sum (x^(i) - mu)^2. For 2, 4, 6: mu = 12/3 = 4, and sigma^2 = [(2 - 4)^2 + (4 - 4)^2 + (6 - 4)^2]/3 = (4 + 0 + 4)/3 ≈ 2.67, so sigma ≈ 1.63.

## 9. A detector has mu1 = 5, sigma1 = 2, mu2 = 3, sigma2 = 1, and epsilon = 0.02. One test point gives p(x) ≈ 0.4 and another, near x1 = 8, x2 = 0.5, gives p(x) ≈ 0.0021. How is p(x) computed from the features, and how is each point classified?

> [!note]- Answer
> Fit one Gaussian per feature and multiply them: p(x) = p(x1; mu1, sigma1^2) × p(x2; mu2, sigma2^2), in general the product over all n features, which assumes the features are independent. The first point has p(x) ≈ 0.4 >= 0.02, so it looks normal. The second has p(x) ≈ 0.0021 < 0.02, so it is flagged as an anomaly — its features are unusually far from their means.

## 10. You have 10,000 good engines and 20 known anomalous ones. How does the video split them into training, cross-validation, and test sets, and what is each set for?

> [!note]- Answer
> Training: 6,000 good engines and no anomalies, used to fit p(x). Cross validation: 2,000 good plus 10 anomalous, used to tune epsilon and choose features. Test: the remaining 2,000 good plus 10 anomalous, used for the final evaluation. Even a handful of labelled anomalies makes it possible to measure whether changes actually help.

## 11. On a test set your detector catches 9 of 10 anomalies but also flags 3 good examples. Compute precision, recall, and F1. Why not just use accuracy?

> [!note]- Answer
> TP = 9, FN = 1, FP = 3. Precision = TP/(TP + FP) = 9/12 = 0.75. Recall = TP/(TP + FN) = 9/10 = 0.9. F1 = 2 × 0.75 × 0.9 / (0.75 + 0.9) = 1.35/1.65 ≈ 0.82. Accuracy is misleading because anomalies are so rare: predicting "normal" for everything scores near 100% while catching nothing, so precision/recall/F1 (or raw TP/FP/FN counts) are used instead.

## 12. Suppose you have too few anomalies to hold out a test set. What is the alternative split, and what risk does it carry?

> [!note]- Answer
> Put all the anomalies, together with the remaining good examples, into the cross-validation set and have no separate test set; tune epsilon and the features on that set. The risk is overfitting your decisions to the cross-validation set, so performance on future real data may be worse than the cross-validation numbers suggest.

## 13. Fraud detection is usually treated as anomaly detection while spam filtering is supervised learning. Explain using the number of positive examples and whether future positives resemble past ones.

> [!note]- Answer
> Anomaly detection fits when positives are very few (often 0–20) against many negatives, and future positives may look different from past ones — exactly fraud, where new fraud patterns keep appearing. Supervised learning fits when there are many labelled positives and future positives resemble the training ones — spam, with large labelled spam collections. Manufacturing defects and machine monitoring are anomaly detection; weather prediction and cancer classification are supervised.

## 14. A feature's histogram is heavily skewed, and your detector keeps missing one type of anomaly. What transformations can make the feature more Gaussian, and what two feature-engineering ideas help with the missed anomalies?

> [!note]- Answer
> Try replacing x with log(x), log(x + c), sqrt(x) = x^0.5, or x^0.4, plotting the histogram each time and keeping whichever looks most bell-shaped, since the Gaussian model then fits normal examples better. For the missed anomalies, do error analysis: examine those examples to find what distinguishes them and add a feature capturing that difference, so p(x) becomes small for them. Ratio features also help — for example CPU load divided by network traffic — because an example can be anomalous through an unusual combination even when each feature alone looks normal.
