# Cheat Sheet - Week 02: Regression with Multiple Input Variables

## Multiple linear regression

- Notation: $x_j$ = feature $j$, $n$ = number of features, $\vec{x}^{(i)}$ = i-th training example as a vector, $x^{(i)}_j$ = feature $j$ of example $i$. Example: $\vec{x}^{(2)} = [1416, 3, 2, 40]$, so $x^{(2)}_3 = 2$ (floors).
- Model: $f_{\vec{w},b}(\vec{x}) = w_1 x_1 + \dots + w_n x_n + b = \vec{w} \cdot \vec{x} + b$. Dot product = multiply matching pairs, add them up. $b$ is a single number, not a vector.
- Example: $0.1 x_1 + 4 x_2 + 10 x_3 - 2 x_4 + 80$ (price in \$1000s): base \$80k, +\$100 per sq ft, +\$4k per bedroom, +\$10k per floor, -\$2k per year of age.
- Multiple linear regression = many features. Univariate = one feature. "Multivariate" is something else.

## Vectorization

- Write operations on whole vectors, not element by element. Shorter code + much faster (parallel CPU/GPU hardware behind NumPy).
- Prediction: `f = np.dot(w, x) + b` instead of a for loop. Python counts from 0: `w[0]` is $w_1$; `range(n)` gives 0 to $n-1$.
- Parameter update: `w = w - alpha * d` updates all parameters in parallel.
- Matters most with large $n$ and large datasets: minutes versus hours.

## Gradient descent for multiple regression

$$J(\vec{w},b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2$$

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

- Only change from one feature: $x^{(i)}$ becomes $x^{(i)}_j$. Simultaneous updates, as always.
- Normal equation: solves $\vec{w}, b$ in one linear-algebra step. Linear regression only, slow for large $n$, libraries may use it in the back end. Gradient descent generalizes; implement that yourself.

## Feature scaling

- Large-range feature -> small parameter; small-range feature -> large parameter. Example: size 300-2000 gets $w_1 = 0.1$; bedrooms 0-5 gets $w_2 = 50$; house (2000, 5) predicts $200 + 250 + 50 = 500$ (\$500k).
- Unscaled: tall skinny contour ellipses, gradient descent bounces back and forth, slow. Scaled to comparable ranges: round contours, direct path.
- Divide by max: $x_1/2000$ (0.15 to 1), $x_2/5$ (0 to 1).
- Mean normalization: $(x_j - \mu_j)/(\text{max} - \text{min})$. $\mu_1 = 600$: $x_1$ becomes -0.18 to 0.82. $\mu_2 = 2.3$: $x_2$ becomes -0.46 to 0.54.
- Z-score: $(x_j - \mu_j)/\sigma_j$. $\sigma_1 = 450$: -0.67 to 3.1. $\sigma_2 = 1.4$: -1.6 to 1.9.
- Aim roughly -1 to +1 per feature (loose: -3 to 3, -0.3 to 0.3, 0 to 3 all fine). Rescale -100 to 100, -0.001 to 0.001, temperature around 100. Almost never any harm; when in doubt, rescale.

## Checking convergence and choosing alpha

- Learning curve: $J$ versus number of iterations. Correct implementation: $J$ decreases every iteration, then flattens when converged (e.g. leveling by 300, flat by 400).
- Iterations needed varies: 30, 1,000, 100,000. Plot the curve; do not guess.
- Automatic test: stop when $J$ decreases by less than $\epsilon$ (e.g. 0.001) in one iteration. Choosing $\epsilon$ is hard; the graph is more reliable.
- $J$ up and down: $\alpha$ too large (overshooting). $J$ always increasing: $\alpha$ too large or a bug (classic: $+$ instead of $-$ in the update).
- Debug: tiny $\alpha$ must decrease $J$ every iteration; if not, bug in code.
- Pick $\alpha$: try values ~3x apart (0.001, 0.003, 0.01, 0.03, 0.1), plot $J$ for a few iterations each, take the largest that still decreases rapidly and consistently, or slightly smaller.

## Feature engineering and polynomial regression

- Feature engineering: design new features from knowledge/intuition by transforming or combining originals. Example: $x_3 = x_1 \times x_2$ (frontage x depth = lot area), model $w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ lets data decide what matters.
- Polynomial regression: features are powers. Quadratic $x, x^2$ fits flattening prices but eventually comes back down. Cubic $x, x^2, x^3$ comes back up. $\sqrt{x}$ flattens, never comes down.
- Scaling is critical: $x$ in 1-1000 means $x^2$ in 1-1,000,000 and $x^3$ in 1-1,000,000,000.
- scikit-learn: standard library, few lines of code, but implement it yourself first so it is not a black box.

## Overfitting and underfitting

- Underfit = high bias: too few features / too simple, misses the pattern, poor even on training data. (Technical bias, different from bias against groups.)
- Just right: fits well, generalizes to new examples.
- Overfit = high variance: too many features, fits training data almost too well (4th-order polynomial through 5 points, $J = 0$, wiggly), poor generalization, predictions vary a lot if data changes slightly.
- Same in classification: straight boundary (underfit), ellipse-like (just right), twisted boundary fitting every point (overfit).
- Addressing overfitting: 1) more training data (best, not always possible), 2) fewer features / feature selection (throws away information), 3) regularization (shrink parameters gently, keep all features).

## Regularization

$$J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

- $\lambda$ = regularization parameter, trades fitting the data against keeping parameters small (simpler, smoother model).
- $\lambda = 0$: overfit. $\lambda$ enormous ($10^{10}$): $w \approx 0$, $f(x) \approx b$, flat line, underfit. In between: just right.
- Penalize all $w_j$ (you do not know which features matter); do not regularize $b$ (makes little difference either way).
- Gradient descent: only $\partial J/\partial w_j$ changes, extra term $+\frac{\lambda}{m} w_j$. $b$ update unchanged.
- Intuition: each iteration first shrinks $w_j$ by factor $\left(1 - \alpha \frac{\lambda}{m}\right)$, e.g. $\alpha = 0.01$, $\lambda = 1$, $m = 50$ gives 0.9998, then the usual update.

## Code quick reference

```python
import numpy as np

def compute_cost(X, y, w, b, lam=0.0):
    m = len(y)
    err = X @ w + b - y
    return np.sum(err ** 2) / (2 * m) + lam * np.sum(w ** 2) / (2 * m)

def gradient_descent(X, y, w, b, alpha, iterations, lam=0.0):
    m = len(y)
    for _ in range(iterations):
        err = X @ w + b - y
        dj_dw = X.T @ err / m + (lam / m) * w   # regularization term
        dj_db = np.sum(err) / m                 # b not regularized
        w = w - alpha * dj_dw                   # simultaneous update
        b = b - alpha * dj_db
    return w, b

# feature scaling (z-score): X_scaled = (X - X.mean(0)) / X.std(0)
# prediction: f = np.dot(w, x) + b
```

## Links

- [[01 - Multiple features]]
- [[02 - Vectorization part 1]]
- [[03 - Vectorization part 2]]
- [[04 - Gradient descent for multiple linear regression]]
- [[05 - Feature scaling part 1]]
- [[06 - Feature scaling part 2]]
- [[07 - Checking gradient descent for convergence]]
- [[08 - Choosing the learning rate]]
- [[09 - Feature engineering]]
- [[10 - Polynomial regression]]
- [[11 - The problem of overfitting]]
- [[12 - Addressing overfitting]]
- [[13 - Cost function with regularization]]
- [[14 - Regularized linear regression]]
