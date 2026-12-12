# Using multiple decision trees

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 9 of 14 (11 min) — Arabic version: [[09 - Using multiple decision trees - عربي]]

## The weakness of a single tree

A single decision tree is highly sensitive to small changes in the data. In the cat example, ear shape was the best root split. Change just one training example — a cat that had pointy ears, round face, no whiskers becomes floppy ears, round face, whiskers present — and suddenly whiskers becomes the highest information gain feature at the root. Different root split, completely different subtrees, a totally different tree. That is not robust.

## Tree ensembles: let many trees vote

The fix is to train not one tree but many, and let them vote. A collection of trees is called a **tree ensemble**. For a new example, run every tree and take the majority vote.

Say three trees classify an example with pointy ears, not round face, whiskers present: tree 1 says cat, tree 2 says not cat, tree 3 says cat. Majority vote: cat — the correct prediction. The diagram below shows this voting.

![](../Charts/chart-ensemble-vote.png)

Because each tree gets only one vote out of many, the ensemble is much less sensitive to what any single tree does, and predictions are more accurate and robust.

## The remaining question

How do you get many different, plausible trees to vote with? The next video covers **sampling with replacement**, the key technique, and the one after uses it to build the random forest.

## Try it yourself

1. Why does changing one training example sometimes change the entire tree, not just one leaf?
2. An ensemble of 5 trees votes: cat, cat, not cat, cat, not cat. What is the final prediction?

## Links

- Previous: [[08 - Regression Trees]]
- Next: [[10 - Sampling with replacement]]
