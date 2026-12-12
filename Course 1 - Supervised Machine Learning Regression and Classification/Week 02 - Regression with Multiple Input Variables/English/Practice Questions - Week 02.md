# Practice Questions - Week 02

Answer each question first, then open the folded answer to check yourself.

## 1. A house has size 1416, 3 bedrooms, 2 floors, age 40. Write $\vec{x}$ for it, give $x_3$, and predict its price with $f(\vec{x}) = 0.1 x_1 + 4 x_2 + 10 x_3 - 2 x_4 + 80$ (price in \$1000s).

> [!note]- Answer
> $\vec{x} = [1416, 3, 2, 40]$ and $x_3 = 2$ (number of floors). Prediction: $0.1(1416) + 4(3) + 10(2) - 2(40) + 80 = 141.6 + 12 + 20 - 80 + 80 = 173.6$, about \$173,600.

## 2. What do $n$, $\vec{x}^{(i)}$, and $x^{(i)}_j$ mean? Why is this model called multiple linear regression and not multivariate regression?

> [!note]- Answer
> $n$ is the total number of features. $\vec{x}^{(i)}$ is the i-th training example as a vector of all its features. $x^{(i)}_j$ is feature j of example i. It is multiple linear regression because there are multiple input features; multivariate regression refers to something else.

## 3. Write the prediction $f_{\vec{w},b}(\vec{x})$ three ways in code: written out, for loop, and vectorized. Which two benefits does the vectorized version have?

> [!note]- Answer
> Written out: `f = w[0]*x[0] + w[1]*x[1] + w[2]*x[2] + b`. Loop: `f = 0; for j in range(n): f += w[j]*x[j]; f += b`. Vectorized: `f = np.dot(w, x) + b`. Benefits: much shorter code, and much faster because NumPy uses parallel CPU/GPU hardware.

## 4. You need $w_j := w_j - 0.1 \, d_j$ for 16 parameters. Write it without and with vectorization, and explain why the vectorized one is faster.

> [!note]- Answer
> Without: `for j in range(16): w[j] = w[j] - 0.1 * d[j]`, 16 sequential steps. With: `w = w - 0.1 * d`, all 16 updates done in parallel by the hardware in one step. The gain grows with thousands of features and large datasets: minutes versus hours.

## 5. Write the gradient descent derivative formulas for multiple linear regression. What is the only difference from the one-feature case?

> [!note]- Answer
> $\partial J/\partial w_j = (1/m) \sum_i (f(\vec{x}^{(i)}) - y^{(i)}) x^{(i)}_j$ and $\partial J/\partial b = (1/m) \sum_i (f(\vec{x}^{(i)}) - y^{(i)})$. The only difference is $x^{(i)}$ becomes $x^{(i)}_j$, the j-th feature of example i, and there is one $w_j$ update per feature, all simultaneous.

## 6. What is the normal equation, and give two reasons gradient descent is preferred for your own implementations.

> [!note]- Answer
> An alternative that solves for $\vec{w}$ and $b$ in one go with linear algebra, no iterations. It works only for linear regression (not logistic regression or neural networks), and it gets slow when the number of features $n$ is large. Libraries may use it in the back end; gradient descent generalizes to other algorithms.

## 7. Size ranges 300-2000, bedrooms 0-5. A house is (2000, 5) with price \$500k. Compare $w_1 = 50, w_2 = 0.1$ versus $w_1 = 0.1, w_2 = 50$ (both $b = 50$), and state the general pattern.

> [!note]- Answer
> First: $50(2000) + 0.1(5) + 50$ is over 100,000 thousand dollars, way off. Second: $0.1(2000) + 50(5) + 50 = 200 + 250 + 50 = 500$, exactly \$500k. Pattern: a feature with large values gets a small parameter; a feature with small values gets a large parameter.

## 8. Why do unscaled features make gradient descent slow, in terms of contour plots? What does scaling do to the contours?

> [!note]- Answer
> $w_1$ ranges about 0-1 while $w_2$ ranges about 10-100, so contours are tall skinny ellipses and gradient descent bounces back and forth for a long time. Scaling features to comparable ranges (both about 0-1) makes contours round like circles, so gradient descent takes a much more direct path to the minimum.

## 9. $x_1$ ranges 300-2000 with $\mu_1 = 600$, $\sigma_1 = 450$. Write the divide-by-max, mean-normalized, and z-score versions of $x_1$ with their ranges. What range should you aim for?

> [!note]- Answer
> Divide by max: $x_1/2000$, about 0.15 to 1. Mean normalization: $(x_1 - 600)/(2000 - 300)$, about -0.18 to 0.82. Z-score: $(x_1 - 600)/450$, about -0.67 to 3.1. Aim roughly -1 to +1 per feature, loosely; rescale things like -100 to 100, -0.001 to 0.001, or values around 100. When in doubt, rescale, it almost never harms.

## 10. Your learning curve decreases, then $J$ jumps up at iteration 50. Later, with a tiny $\alpha$, $J$ still sometimes increases. What do you conclude each time?

> [!note]- Answer
> First: either $\alpha$ is too large (overshooting the minimum) or there is a bug. Second: with a small enough $\alpha$ a correct implementation decreases $J$ every iteration, so if it still increases there is a bug in the code, e.g. updating with $+$ instead of $-$.

## 11. How do you choose $\alpha$ in practice? Give the sequence of values Ng tries and the selection rule.

> [!note]- Answer
> Try values roughly 3x apart: 0.001, 0.003, 0.01, 0.03, 0.1, and so on. For each, run a handful of iterations and plot $J$ versus iterations. Find one that is too small and one that is too large, then pick the largest $\alpha$ that still decreases $J$ rapidly and consistently, or slightly smaller.

## 12. Frontage $x_1$ and depth $x_2$ predict house price. What new feature does Ng engineer and why? Then: why can quadratic polynomial regression be a bad choice for prices, and what must you do about scaling with $x, x^2, x^3$?

> [!note]- Answer
> $x_3 = x_1 x_2$, the lot area, which intuition says predicts price better than width and depth separately; the model $w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ lets the data decide what matters. A quadratic eventually comes back down, implying bigger houses get cheaper. With $x$ in 1-1000, $x^2$ is 1-1,000,000 and $x^3$ is 1-1,000,000,000, so feature scaling is essential before gradient descent.

## 13. A 4th-order polynomial through 5 houses has $J = 0$. Name this problem and its other name, contrast it with the linear and quadratic fits, and list the three ways to address it.

> [!note]- Answer
> Overfitting, also called high variance: fits training data almost too well, wiggly curve, poor generalization. The linear fit underfits (high bias, misses the flattening pattern); the quadratic is just right and generalizes. Address overfitting by: 1) collecting more training data, 2) using fewer features (feature selection, but throws away information), 3) regularization, shrinking parameters while keeping all features.

## 14. Write the regularized cost function and the gradient descent update for $w_j$. What happens at $\lambda = 0$ and at $\lambda = 10^{10}$, and what is the shrink-factor intuition with $\alpha = 0.01$, $\lambda = 1$, $m = 50$?

> [!note]- Answer
> $J(\vec{w},b) = (1/2m)\sum_i (f(\vec{x}^{(i)}) - y^{(i)})^2 + (\lambda/2m)\sum_j w_j^2$. Update: $w_j := w_j - \alpha[(1/m)\sum_i (f(\vec{x}^{(i)}) - y^{(i)})x^{(i)}_j + (\lambda/m) w_j]$; the $b$ update is unchanged since $b$ is not regularized. $\lambda = 0$ means no regularization, overfit wiggly curve. $\lambda = 10^{10}$ forces $w \approx 0$, so $f(x) \approx b$, a flat line, underfit. Intuition: each iteration first multiplies $w_j$ by $(1 - \alpha\lambda/m) = 1 - 0.0002 = 0.9998$, shrinking it slightly before the usual update.
