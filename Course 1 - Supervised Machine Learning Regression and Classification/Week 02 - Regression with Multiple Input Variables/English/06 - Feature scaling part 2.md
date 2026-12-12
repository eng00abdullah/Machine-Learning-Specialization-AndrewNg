# Feature scaling part 2

Course: Supervised Machine Learning: Regression and Classification — Week 02: Regression with Multiple Input Variables
Video 6 of 14 (4 min) — Arabic version: [[06 - Feature scaling part 2 - عربي]]

## Three ways to scale

Running example: $x_1$ = size, 300 to 2,000, mean $\mu_1 = 600$, standard deviation $\sigma_1 = 450$. $x_2$ = bedrooms, 0 to 5, mean $\mu_2 = 2.3$, $\sigma_2 = 1.4$.

**1. Divide by the maximum**

$$x_1 \leftarrow \frac{x_1}{2000} \;\; \text{(ranges about 0.15 to 1)}, \qquad x_2 \leftarrow \frac{x_2}{5} \;\; \text{(ranges 0 to 1)}$$

**2. Mean normalization** — center the feature around zero:

$$x_j \leftarrow \frac{x_j - \mu_j}{\text{max} - \text{min}}$$

$x_1$: $(x_1 - 600)/(2000 - 300)$ ranges about $-0.18$ to $0.82$. $x_2$: $(x_2 - 2.3)/5$ ranges about $-0.46$ to $0.54$. Now features have both negative and positive values, roughly between $-1$ and $+1$.

**3. Z-score normalization** — subtract the mean, divide by the standard deviation $\sigma$:

$$x_j \leftarrow \frac{x_j - \mu_j}{\sigma_j}$$

$x_1$: $(x_1 - 600)/450$ ranges about $-0.67$ to $3.1$. $x_2$: $(x_2 - 2.3)/1.4$ ranges about $-1.6$ to $1.9$. (You do not need to know what standard deviation is for this course; just use the formula.)

The same data before scaling, after mean normalization, and after z-score normalization:

![](../Charts/chart-scaling-methods.png)

## Rule of thumb

Aim for each feature to range roughly from $-1$ to $+1$. This is loose: $-3$ to $+3$ is fine, $-0.3$ to $+0.3$ is fine, 0 to 3 is fine, $-2$ to $+0.5$ is fine.

Rescale when a feature is far from that zone: $-100$ to $+100$ is too big, $-0.001$ to $+0.001$ is too small, and patient temperature 98.6 to 105 degrees Fahrenheit sits around 100, which is large compared to scaled features and slows gradient descent down.

There is almost never any harm in rescaling. When in doubt, just do it.

## Try it yourself

1. A feature ranges 0 to 10,000 with mean 4,000. Write its mean-normalized version and its range.
2. Which of these need rescaling: 0 to 3, $-100$ to $100$, $-0.001$ to $0.001$, $-2$ to $0.5$?

## Links

- Previous: [[05 - Feature scaling part 1]]
- Next: [[07 - Checking gradient descent for convergence]]
