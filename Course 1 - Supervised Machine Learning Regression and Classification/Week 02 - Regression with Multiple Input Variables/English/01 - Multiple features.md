# Multiple features

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 1 of 14 (9 min) — Arabic version: [[01 - Multiple features - عربي]]

## More than one feature

Last week the model used one feature: house size. Now suppose you also know the number of bedrooms, the number of floors, and the age of the house. More information should give a better price prediction.

New notation:

- $x_1, x_2, x_3, x_4$ are the four features. In general $x_j$ is feature $j$, and $n$ is the total number of features (here $n = 4$).
- $\vec{x}^{(i)}$ is the $i$-th training example, now a **vector** (a list of numbers) holding all its features. Example: $\vec{x}^{(2)} = [1416, 3, 2, 40]$.
- $x^{(i)}_j$ is feature $j$ of example $i$. Example: $x^{(2)}_3 = 2$, the number of floors of the second house.

The arrow on top of $\vec{x}$ is optional, it just reminds you it is a vector, not a single number.

## The model

$$f_{\vec{w},b}(\vec{x}) = w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + b$$

Example parameters: $f(\vec{x}) = 0.1 x_1 + 4 x_2 + 10 x_3 - 2 x_4 + 80$, with price in thousands of dollars. Read them like this:

- $b = 80$: base price of about \$80,000 before counting anything else.
- $w_1 = 0.1$: each extra square foot adds $0.1$ thousand dollars, i.e. \$100.
- $w_2 = 4$: each extra bedroom adds about \$4,000.
- $w_3 = 10$: each extra floor adds about \$10,000.
- $w_4 = -2$: each extra year of age subtracts about \$2,000.

## Dot product form

Collect the parameters into a vector $\vec{w} = [w_1, w_2, \dots, w_n]$ and the features into $\vec{x} = [x_1, x_2, \dots, x_n]$. Then the model is written compactly as:

$$f_{\vec{w},b}(\vec{x}) = \vec{w} \cdot \vec{x} + b$$

The **dot product** $\vec{w} \cdot \vec{x}$ multiplies matching pairs and adds them up: $w_1 x_1 + w_2 x_2 + \dots + w_n x_n$. Same model, fewer characters. Note $b$ is still a single number, not a vector.

This model is called **multiple linear regression** (multiple input features). One feature was **univariate** regression. Careful: "multivariate regression" is a different thing, not this.

## Try it yourself

1. With $\vec{x}^{(2)} = [1416, 3, 2, 40]$, what is $x^{(2)}_4$ and what does it mean?
2. Using $f(\vec{x}) = 0.1 x_1 + 4 x_2 + 10 x_3 - 2 x_4 + 80$, predict the price of that second house.

## Links

- Next: [[02 - Vectorization part 1]]
