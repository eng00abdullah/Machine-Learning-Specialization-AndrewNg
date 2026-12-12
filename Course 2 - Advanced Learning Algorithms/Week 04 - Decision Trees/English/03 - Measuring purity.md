# Measuring purity

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 3 of 14 (7 min) — Arabic version: [[03 - Measuring purity - عربي]]

## Entropy: a measure of impurity

To choose splits we need a number for how impure a set of examples is. Let $p_1$ be the fraction of examples that are cats (label 1), and $p_0 = 1 - p_1$ the fraction that are not. The **entropy** of the set is:

$$H(p_1) = -p_1 \log_2(p_1) - p_0 \log_2(p_0)$$

The log is base 2 so the peak of the curve is exactly 1. (Base $e$ would work too, just vertically scaled.) By convention, $0 \log(0)$ is taken to be 0, even though $\log(0)$ is undefined, so pure sets get entropy 0.

## Reading the curve

The chart below plots entropy against $p_1$, with the video's examples marked on it.

![](../Charts/chart-entropy.png)

- 3 cats, 3 dogs: $p_1 = 3/6 = 0.5$, entropy $= 1$. A 50/50 mix is the most impure.
- 5 cats, 1 dog: $p_1 = 5/6 \approx 0.83$, entropy $\approx 0.65$.
- 2 cats, 4 dogs: $p_1 = 2/6 \approx 0.33$, entropy $\approx 0.92$ — more impure than 5-and-1 because it is closer to 50/50.
- All cats ($p_1 = 1$) or all dogs ($p_1 = 0$): entropy $= 0$, completely pure.

So entropy starts at 0, rises to 1 at $p_1 = 0.5$, and comes back down to 0. The closer to a 50/50 mix, the higher the impurity.

## Entropy vs Gini

Open-source packages also offer the **Gini criterion**, another impurity function with a similar 0-to-1-to-0 shape. It works well too; this course sticks with entropy for simplicity. (If the formula looks like logistic loss from Course 1, there is a mathematical reason — not needed here.)

## Try it yourself

1. A node has 4 cats and 4 dogs. What is $p_1$ and what is the entropy?
2. Which set is more impure: 9 cats and 1 dog, or 6 cats and 4 dogs? Explain using the curve, without computing exactly.

## Links

- Previous: [[02 - Learning Process]]
- Next: [[04 - Choosing a split Information Gain]]
