# Cheat Sheet - Week 03: Classification

## Binary classification basics

- Classification: $y$ takes one of a small handful of values. Binary = two classes: 0/1 = false/true = no/yes.
- Negative class = 0 (absence, e.g. not spam). Positive class = 1 (presence, e.g. spam). Not good/bad; the assignment is somewhat arbitrary.
- Examples: spam or not, fraudulent transaction or not, malignant tumor or not.
- Linear regression is a bad classifier: with a 0.5 threshold it can look fine, but one far-away correctly labeled example tilts the line and shifts the decision boundary, ruining predictions. Logistic regression output is always in $[0, 1]$ and avoids this. Despite the name (historical), logistic regression is for classification.

## Sigmoid and the logistic model

$$g(z) = \frac{1}{1 + e^{-z}}, \qquad e \approx 2.7$$

- $z$ large → $g(z) \approx 1$. $z$ very negative → $g(z) \approx 0$. $g(0) = 0.5$. Always between 0 and 1.

$$z = \vec{w} \cdot \vec{x} + b, \qquad f_{\vec{w},b}(\vec{x}) = g(z) = \frac{1}{1 + e^{-(\vec{w} \cdot \vec{x} + b)}}$$

- Interpretation: $f(\vec{x}) = P(y = 1 \mid \vec{x})$. Output 0.7 = 70% chance $y = 1$, so 30% chance $y = 0$ (they add to 1).

## Decision boundary

- Threshold 0.5: $\hat{y} = 1$ if $f(\vec{x}) \geq 0.5$, else $\hat{y} = 0$.
- $f(\vec{x}) \geq 0.5 \iff g(z) \geq 0.5 \iff z \geq 0$. So predict 1 exactly when $\vec{w} \cdot \vec{x} + b \geq 0$.
- Boundary = where $z = 0$. Example: $w_1 = w_2 = 1$, $b = -3$ → line $x_1 + x_2 = 3$; right side predict 1, left side predict 0.
- Polynomial features bend it: $z = x_1^2 + x_2^2 - 1$ → circle $x_1^2 + x_2^2 = 1$, predict 1 outside, 0 inside. Higher-order terms → ellipses, irregular shapes. Raw features only → always a straight line.

## Cost function

- Squared error + sigmoid = non-convex, many local minima. Bad choice.
- Loss per example: $L = -\log(f(\vec{x}))$ if $y = 1$; $L = -\log(1 - f(\vec{x}))$ if $y = 0$.
  - $y = 1$, $f = 0.99$ → loss ≈ 0.01. $f = 0.5$ → 0.69. $f = 0.1$ → 2.30. $f \to 0$ → loss → infinity.
  - $y = 0$ mirrors it: confident wrong prediction (0.999) is penalized hugely.
- Simplified one-line loss (works because $y \in \{0, 1\}$, one term always vanishes):

$$L(f(\vec{x}), y) = -y \log(f(\vec{x})) - (1 - y) \log(1 - f(\vec{x}))$$

$$J(\vec{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(f(\vec{x}^{(i)})\right) + \left(1 - y^{(i)}\right) \log\left(1 - f(\vec{x}^{(i)})\right) \right]$$

- This cost is convex (smooth bowl, one global minimum) → gradient descent reliable. Derived from maximum likelihood estimation (details not required).

## Gradient descent for logistic regression

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

- Updates look identical to linear regression; the difference is $f$ now includes the sigmoid.
- Simultaneous update, monitor $J$ vs iterations, vectorize for speed, feature scaling helps convergence.
- scikit-learn `LogisticRegression` does this for you; practitioners use it daily.

## Regularized logistic regression

$$J(\vec{w}, b) = \text{logistic cost} + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

- Penalizes large $w_j$; prevents overfit boundaries from high-order polynomials / many features.
- Gradient gains one term: $\dfrac{\partial J}{\partial w_j} = \dfrac{1}{m} \sum_i \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)} + \dfrac{\lambda}{m} w_j$. $b$ update unchanged (b not regularized).
- Bigger $\lambda$ → smaller weights, smoother boundary. In week03_code.py: $\lambda$ 0→100 shrinks $|w|$ 6.85→0.40.

## Interview: Fei-Fei Li (human-centered AI)

- Physics → intelligence as the north-star question; AI is "pre-Newtonian", still young, much left to do.
- ImageNet: object-recognition north star + data scale (Caltech 101, ~30k images → ImageNet 22,000 classes, 15M images) beat overfitting/hand-engineered features.
- Ambient intelligence in healthcare: ~250k US deaths/year from medical errors; sensors + privacy (depth cameras, on-device inference, federated learning, differential privacy).
- HAI + policy: fairness, privacy, compute concentration; NAIR for public-sector compute/data access.
- AI4ALL: representation in AI — "AI will change the world, who will change AI?"

## Code quick reference

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_cost(w, b, X, y, lam=0.0):
    f = sigmoid(X @ w + b)
    loss = -y * np.log(f + 1e-15) - (1 - y) * np.log(1 - f + 1e-15)
    return np.mean(loss) + (lam / (2 * len(y))) * np.sum(w ** 2)

def gradient_descent(X, y, w, b, alpha, iterations, lam=0.0):
    m = len(y)
    for _ in range(iterations):
        err = sigmoid(X @ w + b) - y
        dj_dw = (X.T @ err) / m + (lam / m) * w
        dj_db = np.mean(err)
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b
    return w, b

# predict: y_hat = 1 where sigmoid(X @ w + b) >= 0.5
```

## Links

- [[01 - Motivations]]
- [[02 - Logistic regression]]
- [[03 - Decision boundary]]
- [[04 - Cost function for logistic regression]]
- [[05 - Simplified Cost Function for Logistic Regression]]
- [[06 - Gradient Descent Implementation]]
- [[07 - Regularized logistic regression]]
- [[08 - Andrew Ng and Fei-Fei Li on Human-Centered AI]]
