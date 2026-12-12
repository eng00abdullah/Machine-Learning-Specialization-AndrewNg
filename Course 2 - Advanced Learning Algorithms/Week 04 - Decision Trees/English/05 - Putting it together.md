# Putting it together

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 5 of 14 (8 min) — Arabic version: [[05 - Putting it together - عربي]]

## The overall algorithm

1. Start with all training examples at the root node.
2. Compute information gain for every feature; split on the feature with the highest gain, sending examples to the left and right branches.
3. Repeat the splitting process on the left branch, then the right branch, and so on.
4. Stop when a stopping criterion is met: the node is 100% one class (entropy 0), splitting would exceed the maximum depth, the information gain is below a threshold, or the number of examples in the node is below a threshold.

## Walking through the cat example

At the root, ear shape has the highest information gain (0.28), so split on it: 5 pointy-ear examples left, 5 floppy-ear examples right.

Focus on the left subset (4 cats, 1 dog). It is not pure, so compute information gain for each feature on just these 5 examples, as if this node were the root of its own tree. Ear shape gives gain 0 (all pointy here); face shape beats whiskers, so split on face shape. Left: 4 cats, pure, leaf predicts cat. Right: 1 dog, pure, leaf predicts not cat.

Now the right subset (1 cat, 4 dogs). Same procedure: whiskers has the highest gain, split on it, and both sides come out pure — leaf predicts cat on the whiskers-present side, not cat on the other.

## Recursion

Notice the pattern: building the whole tree meant building a smaller tree on the left subset and another on the right subset. This is a **recursive algorithm** — the procedure calls itself on smaller pieces. That is why software implementations of decision trees are usually written recursively. You do not need to fully master recursion to use the libraries or do the assignments, but it is how you would implement it from scratch.

## Choosing maximum depth

Larger maximum depth means a bigger tree that can learn a more complex function — like a higher-degree polynomial or a larger neural network — but with more overfitting risk. In theory you can pick it with cross-validation; in practice, open-source libraries have good defaults and somewhat better ways of choosing it for you. The same goes for the other stopping thresholds.

Prediction is the procedure from the first video: start at the root, follow the decisions down, and output the leaf's prediction.

## Try it yourself

1. In the left subset (pointy ears), why is the information gain of splitting on ear shape exactly 0?
2. What happens to overfitting risk as maximum depth increases, and what is it analogous to in polynomial regression?

## Links

- Previous: [[04 - Choosing a split Information Gain]]
- Next: [[06 - Using one-hot encoding of categorical features]]
