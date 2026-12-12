# Learning Process

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 2 of 14 (11 min) — Arabic version: [[02 - Learning Process - عربي]]

## Building the tree step by step

Start with all 10 cat/dog examples at the root. First decision: which feature to split on at the root? Say the algorithm picks ear shape. The 5 pointy-ear examples go to the left branch, the 5 floppy-ear examples to the right.

Now focus only on the left branch (5 examples: 4 cats, 1 dog) and pick the next feature, say face shape. The 4 round-face examples go left — they are all cats, so instead of splitting further, create a leaf node that predicts cat. The 1 not-round example goes right; it is a dog, so that leaf predicts not cat.

Then repeat on the right branch (5 examples: 1 cat, 4 dogs). Split on whiskers: the 1 example with whiskers present is a cat, the 4 without are dogs. Both subsets are completely **pure** — all one class — so both become leaf nodes.

## Key decision 1: which feature to split on?

At each node the algorithm chooses the feature that maximizes **purity**: subsets as close as possible to all cats or all dogs. If we had a magic feature like "has cat DNA", splitting on it would give 5/5 cats on the left and 0/5 on the right — both perfectly pure. With the real features, the splits at the root give:

- Ear shape: 4/5 cats left, 1/5 right
- Face shape: 4/7 cats left, 1/3 right
- Whiskers: 3/4 cats left, 2/6 right

Which is best? The next videos define **entropy** to measure impurity, and **information gain** to compare splits.

## Key decision 2: when to stop splitting?

Common stopping criteria:

- The node is 100% one class (all cats or all dogs) — make a leaf.
- Splitting would exceed a **maximum depth**. Depth counts hops from the root: root is depth 0, its children depth 1, and so on. Limiting depth keeps the tree small and less prone to overfitting.
- The improvement in purity (information gain) from splitting is below a threshold — not worth it.
- The number of examples in the node is below a threshold. For example, a node with 3 examples (1 cat, 2 dogs) could just become a leaf predicting not cat, the majority class.

Smaller trees are easier to handle and overfit less, which is the point of all these criteria.

## A note on the algorithm feeling messy

Decision trees evolved through many researchers adding refinements — new split criteria, new stopping rules — so the full algorithm has a lot of pieces. That is normal; the pieces fit together into something very effective, and open-source libraries make good default choices for things like maximum depth so you rarely set them by hand.

## Try it yourself

1. A node contains 3 examples: 1 cat and 2 dogs. If you stop splitting here, what does the leaf predict, and why might stopping be a good idea?
2. The root is depth 0. If maximum depth is 2, how many decision nodes can a path from root to leaf pass through at most?

## Links

- Previous: [[01 - Decision tree model]]
- Next: [[03 - Measuring purity]]
