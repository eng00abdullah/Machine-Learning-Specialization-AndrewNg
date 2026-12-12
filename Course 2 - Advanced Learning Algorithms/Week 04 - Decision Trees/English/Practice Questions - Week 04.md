# Practice Questions - Week 04

Answer each question first, then open the folded answer to check yourself.

## 1. In the cat tree, the root splits on ear shape, the pointy branch splits on face shape, and the floppy branch splits on whiskers. What is predicted for floppy ears, round face, whiskers present? Name the node types you pass through.

> [!note]- Answer
> Root (ear shape): floppy, go right. Decision node (whiskers): present, go to the leaf. Leaf predicts cat. Face shape is never checked on this path. Root and whiskers nodes are decision nodes; the final box is a leaf node.

## 2. A node has 6 cats and 2 dogs. Compute p1 and the entropy. Is it more or less impure than a node with 2 cats and 4 dogs (H = 0.92)?

> [!note]- Answer
> p1 = 6/8 = 0.75, p0 = 0.25. H = -0.75 log2(0.75) - 0.25 log2(0.25) ≈ 0.31 + 0.50 = 0.81. Less impure than 0.92, because 0.75 is farther from the 50/50 mix than 1/3 is.

## 3. Write the entropy formula. Why log base 2, and what value is used for 0 log(0)?

> [!note]- Answer
> H(p1) = -p1 log2(p1) - p0 log2(p0), with p0 = 1 - p1. Base 2 makes the peak of the curve exactly 1 at p1 = 0.5; another base just rescales it. By convention 0 log(0) is taken as 0, so pure sets have entropy 0.

## 4. Root entropy is 1. A split sends 5/10 examples left with H = 0.72 and 5/10 right with H = 0.72. What is the information gain, and which feature is this in the cat example?

> [!note]- Answer
> IG = 1 - [0.5 × 0.72 + 0.5 × 0.72] = 1 - 0.72 = 0.28. This is ear shape, the best root split (whiskers 0.12, face shape 0.03).

## 5. Why is the weighted average of left/right entropy used instead of a simple average?

> [!note]- Answer
> Because impurity matters more when it affects more examples. A large impure subset is worse than a tiny impure one, so each side's entropy is weighted by the fraction of examples that went there (w_left, w_right).

## 6. List four stopping criteria for splitting, and say what a leaf predicts if you stop at a node with 1 cat and 2 dogs.

> [!note]- Answer
> Node is 100% one class (entropy 0); maximum depth would be exceeded; information gain below a threshold; number of examples in the node below a threshold. The leaf predicts the majority class: not cat. Stopping keeps the tree smaller and reduces overfitting.

## 7. Ear shape now takes three values: pointy, floppy, oval. How do you encode it, and what does an oval-eared animal look like after encoding?

> [!note]- Answer
> One-hot encoding: replace it with k = 3 binary features (pointy?, floppy?, oval?). Oval becomes (0, 0, 1). Exactly one feature is 1 in each row, and the binary-feature tree algorithm applies unchanged. The same encoding feeds neural networks.

## 8. For the weight feature, thresholds 8, 9, 13 give information gains 0.24, 0.61, 0.40. Which threshold is chosen, and how are candidate thresholds generated in general?

> [!note]- Answer
> Weight <= 9, with the highest gain 0.61 (it also beats ear shape's 0.28, so it would win the root). In general, sort the examples by the feature and test midpoints between consecutive sorted values: 10 examples give 9 candidate thresholds.

## 9. In a regression tree, what does a leaf predict, and what replaces entropy when choosing splits? Use the video's numbers.

> [!note]- Answer
> The leaf predicts the average of its training targets (e.g. 8.35 lbs for pointy ears, round face). Splits are chosen by reduction in variance: root variance 20.51, ear shape reduces it by 8.84, whiskers by 6.22, face shape by 0.64, so ear shape is chosen.

## 10. Why is a single decision tree not robust? What does a tree ensemble do about it?

> [!note]- Answer
> Changing even one training example can change the best root split, which changes both subtrees and the whole tree. An ensemble trains many trees and takes a majority vote, so each tree has only one vote out of many and the overall prediction is far less sensitive.

## 11. You sample with replacement 10 times from 10 examples. Describe two ways the new set differs from the original, and why replacement is essential.

> [!note]- Answer
> Some examples are repeated and some original examples never appear. Without replacement, drawing 10 from 10 always returns the identical set, so every tree would be the same and voting would add nothing.

## 12. Describe bagging and the extra step that makes it a random forest. What B and k are typical?

> [!note]- Answer
> Bagging: B times, sample with replacement a set of size m and train a tree; predict by vote. Random forest adds feature randomization: at each node, choose the split only from a random subset of k of the n features. Typical B is about 100 (larger never hurts, diminishing returns); typical k is sqrt(n).

## 13. How does boosting differ from bagging, and what is XGBoost? Name two implementation details from the video.

> [!note]- Answer
> In bagging every example is equally likely to be sampled each time. In boosting, examples the previous trees misclassify get higher probability, so each new tree focuses on past mistakes (deliberate practice). XGBoost (eXtreme Gradient Boosting) is the standard fast open-source implementation. Details: it assigns example weights instead of literally resampling, and it has built-in regularization plus good defaults for splitting/stopping.

## 14. When would you pick XGBoost over a neural network, and when the reverse? Give two reasons each way.

> [!note]- Answer
> XGBoost: tabular/structured (spreadsheet-like) data, where trees excel; fast training, which speeds up the iterative development loop; a small single tree is also interpretable. Neural network: unstructured data (images, audio, text) or mixed data; transfer learning when labeled data is small; systems of models that should train jointly with gradient descent.
