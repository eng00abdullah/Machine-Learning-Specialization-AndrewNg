# Decision boundary

Course: Supervised Machine Learning: Regression and Classification — Week 03: Classification
Video 3 of 8 (8 min) — Arabic version: [[03 - Decision boundary - عربي]]

## From probability to a prediction

Recap: $z = \vec{w} \cdot \vec{x} + b$, then $f(\vec{x}) = g(z) = \dfrac{1}{1 + e^{-z}}$, read as $P(y = 1 \mid \vec{x})$. To output an actual class, pick a threshold — the common choice is 0.5:

- $f(\vec{x}) \geq 0.5$ → predict $\hat{y} = 1$
- $f(\vec{x}) < 0.5$ → predict $\hat{y} = 0$

Now the key chain of equivalences. $f(\vec{x}) \geq 0.5$ exactly when $g(z) \geq 0.5$, and from the sigmoid's shape that is exactly when $z \geq 0$. So:

$$\hat{y} = 1 \iff \vec{w} \cdot \vec{x} + b \geq 0, \qquad \hat{y} = 0 \iff \vec{w} \cdot \vec{x} + b < 0$$

## The boundary line

With two features, $z = w_1 x_1 + w_2 x_2 + b$. The set of points where $z = 0$ is the **decision boundary** — where the model is neutral between the classes. Example from the video: $w_1 = 1$, $w_2 = 1$, $b = -3$. The boundary is $x_1 + x_2 - 3 = 0$, i.e. the line $x_1 + x_2 = 3$. Points to the right of the line get predicted 1, points to the left get predicted 0. Different parameters, different line.

This chart draws that exact boundary with positive examples as red crosses and negatives as blue circles:

![](../Charts/chart-decision-boundary.png)

## Polynomial features bend the boundary

Just like polynomial regression last week, you can feed polynomial features into logistic regression. With $z = w_1 x_1^2 + w_2 x_2^2 + b$ and parameters $w_1 = w_2 = 1$, $b = -1$, the boundary $z = 0$ becomes $x_1^2 + x_2^2 = 1$ — a circle. Outside the circle predict 1, inside predict 0:

![](../Charts/chart-circle-boundary.png)

Higher-order terms ($z = w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2 + b$) give even more complex boundaries: ellipses, or irregular closed shapes where you predict 1 inside and 0 outside. So logistic regression can fit pretty complex data — as long as you include the polynomial features. With only the raw features $x_1, x_2, \dots$ the decision boundary is always a straight line.

Next: how to actually train this — the cost function, then gradient descent.

## Try it yourself

1. With $w_1 = 1$, $w_2 = 1$, $b = -3$, what does the model predict for $(x_1, x_2) = (1, 1)$ and for $(2, 2)$? What is $f(\vec{x})$ roughly in each case — above or below 0.5?
2. Why is the decision boundary always a straight line when you only use the original features?

## Links

- Previous: [[02 - Logistic regression]]
- Next: [[04 - Cost function for logistic regression]]
