# When to use decision trees

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 13 of 14 (9 min) — Arabic version: [[13 - When to use decision trees - عربي]]

## Decision trees and tree ensembles

**Strengths**

- **Tabular (structured) data**: if your dataset looks like a giant spreadsheet — house size, bedrooms, floors, age — trees are a strong candidate, for both classification and regression, with categorical or continuous features.
- **Fast to train**: this matters for the iterative loop of ML development. If training takes minutes instead of hours, you can iterate and improve much faster.
- **Small trees are interpretable**: a single tree with a few dozen nodes can be printed and read. But interpretability is often overstated — an ensemble of 100 trees with hundreds of nodes each is not really human-readable.

**Weaknesses**

- **Unstructured data**: images, video, audio, and text are not spreadsheet-shaped, and trees are not recommended there.

If you use trees, use **XGBoost** for most applications. An ensemble costs a bit more compute than a single tree; only with a very constrained budget would you pick the single tree.

## Neural networks

**Strengths**

- Work on all data types: tabular, unstructured, and mixed structured + unstructured. On tabular data, neural networks and trees are often competitive; on unstructured data, neural networks are clearly preferred.
- **Transfer learning**: pre-train on a large dataset, then adapt to your small one — critical when labeled data is scarce.
- **Systems of models**: multiple neural networks can be strung together and trained jointly with gradient descent. Trees can only be trained one at a time.

**Weaknesses**

- Can be slower to train, especially large networks.

## Rule of thumb

Spreadsheet-like data: try XGBoost first. Images, audio, text, or mixed data, or when transfer learning matters: neural network.

This is also the end of the course videos: you have neural networks, decision trees, and practical advice for applying ML. Next in the specialization is unsupervised learning, where there are no labels $y$ at all. And, in the video's words: may the forest be with you.

## Try it yourself

1. You have a spreadsheet of house features to predict prices, and separately a set of house photos to classify. Which algorithm family for each, and why?
2. Why is the interpretability advantage of trees weaker for a random forest than for a single small tree?

## Links

- Previous: [[12 - XGBoost]]
- Next: [[14 - Andrew Ng and Chris Manning on Natural Language Processing]]
