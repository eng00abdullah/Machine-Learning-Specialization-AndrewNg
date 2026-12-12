# Cheat Sheet - Week 01: Introduction to Machine Learning

## What machine learning is

- Definition (Arthur Samuel, 1950s): the field of study that gives computers the ability to learn without being explicitly programmed.
- Samuel's checkers program played tens of thousands of games against itself and became better than Samuel. Lesson: more chances to learn = better performance.
- Already everywhere: search ranking, photo tagging, recommendations, voice-to-text, spam filters, wind turbines, medical diagnosis, factory visual inspection.
- McKinsey: about $13 trillion/year of added value by 2030, mostly outside the software industry.
- AGI (human-level intelligence) is far away; learning algorithms are the believed path toward it.

## Supervised vs unsupervised

- Supervised: learn x -> y from examples with right answers (labels). About 99% of ML's economic value today.
  - Regression: predict a number from infinitely many possibilities (house price: 150k, 183k, ...).
  - Classification: predict a category from a small set (benign 0 / malignant 1, cat/dog; can be 3+ classes).
- Unsupervised: data has x only, no y. Find structure yourself.
  - Clustering: group similar points (Google News, DNA types, market segmentation).
  - Anomaly detection: flag unusual events (fraud detection).
  - Dimensionality reduction: compress big data to much smaller, lose little information.

## Notation

- $x$ = input feature, $y$ = output target, $m$ = number of training examples.
- $(x^{(i)}, y^{(i)})$ = i-th training example. Superscript is an index, not an exponent.
- $\hat{y} = f(x)$ = prediction (estimate); $y$ = true value.
- Portland housing: $m = 47$, first example $x^{(1)} = 2104$ sq ft, $y^{(1)} = 400$ ($400k). 1,250 sq ft house predicts about $220k-$250k.

## Linear regression with one variable (univariate)

$$f_{w,b}(x) = wx + b$$

- $w$ = slope, $b$ = y-intercept. Parameters (coefficients/weights) are what training adjusts.
- Examples: $w=0, b=1.5$ flat line predicting 1.5; $w=0.5, b=0$ slope 0.5 through origin; $w=0.5, b=1$ slope 0.5, intercept 1.

## Cost function (squared error)

$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)^2$$

- Error = $\hat{y}^{(i)} - y^{(i)}$. Divide by $m$ so cost does not grow with dataset size; extra 2 makes derivatives neat.
- Goal: minimize $J(w,b)$. Small $J$ = line fits well.
- Simplified $f(x) = wx$ on (1,1), (2,2), (3,3): $J(1) = 0$, $J(0.5) \approx 0.58$, $J(0) \approx 2.33$, $J(-0.5) \approx 5.25$. $J(w)$ is a U-shaped parabola.
- Two parameters: $J(w,b)$ is a 3D bowl. Contour plot = ellipses of equal cost; minimum at the center of the smallest ellipse. Bad example: $w = -0.15$, $b = 800$ (far from center, high cost). Flat: $w = 0$, $b = 360$.

## Gradient descent

Repeat until convergence, simultaneous update:

$$w := w - \alpha \frac{d}{dw} J(w,b), \qquad b := b - \alpha \frac{d}{db} J(w,b)$$

- $\alpha$ = learning rate (small positive, e.g. 0.01), controls step size. Derivative = slope of tangent line, controls direction.
- Positive slope -> $w$ decreases (move left). Negative slope -> $w$ increases (move right). Sign always points downhill.
- Start anywhere (common: $w = 0$, $b = 0$); demo used $w = -0.1$, $b = 900$.
- $\alpha$ too small: works but incredibly slow. $\alpha$ too large: overshoots, cost increases, may diverge.
- At a minimum derivative = 0, so $w$ stays ($w = 5$, $\alpha = 0.1$: $5 - 0.1 \times 0 = 5$).
- Steps shrink automatically near the minimum because the derivative shrinks, even with fixed $\alpha$.
- Simultaneous update: compute both updates from old $w, b$ (temp variables), then assign both.
- Local minima: non-bowl costs (neural nets) can trap you depending on the start. Linear regression cost is convex: one global minimum, always converges with a sane $\alpha$.

## Gradient descent for linear regression

$$\frac{d}{dw} J = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x^{(i)}, \qquad \frac{d}{db} J = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)$$

- The 2 from the square cancels the 2 in $1/(2m)$.
- Batch gradient descent: every step uses all $m$ training examples.

## Code quick reference

```python
import numpy as np

def compute_cost(w, b, x, y):
    return np.sum((w * x + b - y) ** 2) / (2 * len(x))

def gradient_descent(x, y, w, b, alpha, iterations):
    m = len(x)
    for _ in range(iterations):
        err = w * x + b - y
        dj_dw = np.sum(err * x) / m
        dj_db = np.sum(err) / m
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b
    return w, b
```

## Links

- [[01 - Welcome to machine learning]]
- [[02 - Applications of machine learning]]
- [[03 - What is machine learning]]
- [[04 - Supervised learning part 1]]
- [[05 - Supervised learning part 2]]
- [[06 - Unsupervised learning part 1]]
- [[07 - Unsupervised learning part 2]]
- [[08 - Jupyter Notebooks]]
- [[09 - Linear regression model part 1]]
- [[10 - Linear regression model part 2]]
- [[11 - Cost function formula]]
- [[12 - Cost function intuition]]
- [[13 - Visualizing the cost function]]
- [[14 - Visualization examples]]
- [[15 - Gradient descent]]
- [[16 - Implementing gradient descent]]
- [[17 - Gradient descent intuition]]
- [[18 - Learning rate]]
- [[19 - Gradient descent for linear regression]]
- [[20 - Running gradient descent]]
