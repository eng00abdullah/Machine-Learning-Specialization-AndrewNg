# Classification with multiple outputs

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 10 of 15 (4 min, optional) — Arabic version: [[10 - Classification with multiple outputs - عربي]]

## Several labels at once (optional)

**Multi-label classification** is different from multiclass: one input can carry several labels at the same time. Self-driving example: given a photo, is there a car? A bus? A pedestrian? The target $\vec{y}$ is a vector, e.g. $[1, 0, 1]$ = car yes, bus no, pedestrian yes. Contrast multiclass, where $y$ is a single number (one digit out of 10).

Two ways to build it:

1. Three separate networks (cars, buses, pedestrians) — perfectly reasonable.
2. One network with a 3-unit output layer, **sigmoid on each unit**, since these are three independent binary questions:

$$\vec{a}^{[3]} = \big[a^{[3]}_1, a^{[3]}_2, a^{[3]}_3\big] = \big[P(\text{car}), P(\text{bus}), P(\text{pedestrian})\big]$$

The chart below contrasts one-label multiclass output with multi-label output.

![](../Charts/chart-multilabel.png)

Note the outputs need not sum to 1 — car and pedestrian can both be present. That is the giveaway versus softmax.

## Try it yourself

1. Tagging a photo with every animal in it: multiclass or multi-label?
2. Why sigmoid here and not softmax?

## Links

- Previous: [[09 - Improved implementation of softmax]]
- Next: [[11 - Advanced Optimization]]
