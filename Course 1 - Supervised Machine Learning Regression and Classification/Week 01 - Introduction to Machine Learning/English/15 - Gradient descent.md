# Gradient descent

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 15 of 20 (8 min) — Arabic version: [[15 - Gradient descent - عربي]]

## The algorithm that finds the minimum

**Gradient descent** is the systematic way to find $w$ and $b$ that minimize $J(w,b)$. It is used all over ML — not just linear regression, but training advanced neural networks (deep learning, course 2) too. It also generalizes: it can minimize a cost with many parameters, $J(w_1, w_2, \dots, w_n, b)$, not just two.

## How it works: walk downhill

1. Start with initial guesses for $w$ and $b$. For linear regression the initial values do not matter much; $w = 0$, $b = 0$ is a common choice.
2. Repeatedly change $w$ and $b$ a little, each time trying to reduce $J$.
3. Stop when $J$ settles at or near a minimum.

Picture the cost surface as a hilly park. You are standing on a hill and want to get to the bottom of a valley. Spin 360 degrees, look around, and ask: which direction should my tiny baby step go to head downhill as fast as possible? That is the direction of **steepest descent**. Take the step, then repeat from the new point — look around, step, look around, step — until you reach the bottom of a valley, a **local minimum**.

## Local minima and starting points

For functions that are not bowl-shaped (like neural network costs), there can be more than one valley. Start a couple of steps to the right and gradient descent can end in a totally different valley. Both valley bottoms are local minima: once you are heading into one, gradient descent will not lead you to the other.

> [!tip]- Hint
> For linear regression with the squared error cost, this worry disappears: the cost is always a bowl with a single global minimum (video 19). Local minima matter for more complex models.

## Try it yourself

1. Why can the starting point change where gradient descent ends up?
2. What is the "direction of steepest descent" in the hill picture?

## Links

- Previous: [[14 - Visualization examples]]
- Next: [[16 - Implementing gradient descent]]
