# Sampling with replacement

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 10 of 14 (11 min) — Arabic version: [[10 - Sampling with replacement - عربي]]

## The token demo

Put four tokens — red, yellow, green, blue — in a bag. Sample four times **with replacement**: pick one out, note it, put it back, shake, pick again. One run gives: green, yellow, blue, blue. Blue appears twice, red never. Repeat the procedure and you might get red, yellow, red, green, or green, green, blue, red — a different result each time.

The "with replacement" part is critical. Without putting tokens back, drawing four tokens from a bag of four always gives the same four tokens. Replacing each pick is what creates variety, including repeats and omissions.

The diagram below shows the bag and one sampled sequence.

![](../Charts/chart-sampling.png)

## Applied to training sets

Now put the 10 cat/dog training examples in a theoretical bag (please do not put a real cat in a bag) and sample with replacement 10 times. You get a new training set of the same size, 10, but some examples are repeated and some original examples never appear. The new set is similar to the original, but also quite different.

That is exactly what we need for tree ensembles: a way to generate many slightly different training sets, train a tree on each, and let them vote. The next video puts it together as the random forest algorithm.

## Try it yourself

1. You sample with replacement 10 times from 10 examples. Can the new set contain the same example three times? Can it miss an original example entirely?
2. Why would sampling without replacement be useless for building an ensemble?

## Links

- Previous: [[09 - Using multiple decision trees]]
- Next: [[11 - Random forest algorithm]]
