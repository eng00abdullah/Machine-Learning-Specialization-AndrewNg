# Bias variance and neural networks

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 9 of 17 (6 min) — Arabic version: [[09 - Bias variance and neural networks - عربي]]

## Escaping the tradeoff

With polynomials there is a bias–variance tradeoff: too simple (linear) gives high bias, too complex gives high variance, and you pick something in between, like a quadratic, plus tune $\lambda$. Large neural networks with lots of data give a way out of that tradeoff. A large network trained on a small-to-moderate dataset is a low bias machine: make it big enough and it can almost always fit the training set well, as long as the training set is not enormous.

## The recipe

1. Train, then check $J_{train}$ against a baseline like human-level performance. If it is high, you have high bias: use a bigger network (more hidden layers or more hidden units per layer) and repeat until the training error is near your target.
2. Then check $J_{cv}$. If the network does well on training but not on cross-validation, that gap means high variance: get more data, retrain, and go around the loop again.

The chart below shows this loop: fix bias with a bigger network first, then fix variance with more data.

![](../Charts/chart-nn-bias-variance.png)

The limits are practical: bigger networks get computationally expensive (GPUs help a lot here), and sometimes you simply cannot get more data. Note also that which problem you have can change during development — fixing bias may reveal variance, and so on.

## Bigger is (almost) never worse

A common worry: will a too-big network overfit? With well-chosen regularization, a larger network usually does as well as or better than a smaller one. The main cost is slower training and inference, not worse performance.

Regularizing a network looks like what you would expect — average loss plus $\frac{\lambda}{2m}\sum w^2$ summed over all weights (the $b$'s are usually not regularized, and it barely matters). In TensorFlow you add it per layer:

```python
layer = Dense(..., activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(0.01))
```

Here 0.01 is the value of $\lambda$; you can use the same value for all layers.

Two takeaways: a larger network hardly ever hurts if you regularize appropriately (it just slows things down), and a large network is usually low bias, so in practice you mostly end up fighting variance rather than bias.

## Try it yourself

1. Your network's $J_{train}$ is near human-level error but $J_{cv}$ is far above it. According to the recipe, what do you do next, and why not shrink the network?
2. Why does the recipe check training error before cross-validation error?

## Links

- Previous: [[08 - Deciding what to try next revisited]]
- Next: [[10 - Iterative loop of ML development]]
