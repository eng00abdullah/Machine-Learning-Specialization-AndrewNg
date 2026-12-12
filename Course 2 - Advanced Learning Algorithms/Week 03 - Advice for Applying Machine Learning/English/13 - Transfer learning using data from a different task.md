# Transfer learning using data from a different task

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 13 of 17 (8 min) — Arabic version: [[13 - Transfer learning using data from a different task - عربي]]

## The idea

When your own labeled data is small, you can borrow what a network already learned on a different, much bigger task. Say you want to recognize handwritten digits 0–9 but have few labeled digit images. First train a network on a huge dataset instead — for example 1 million images of cats, dogs, cars, people and so on, across 1,000 classes. That network learns parameters $W^{[1]},b^{[1]}$ up to $W^{[4]},b^{[4]}$ in its hidden layers, plus $W^{[5]},b^{[5]}$ for the 1,000-class output layer.

To transfer it, copy the network, keep the first four layers' parameters, throw away the output layer, and put in a new small one with only 10 units, one per digit. $W^{[5]},b^{[5]}$ can't be copied because that layer changed size, so the new output parameters start from scratch. Then you keep training on your small digit dataset, starting from the copied values instead of random ones.

The chart below shows the two steps: pre-train on the big task, then fine-tune on your small one.

![](../Charts/chart-transfer-learning.png)

## Two ways to fine-tune

- Option 1: freeze $W^{[1]},b^{[1]}$ through $W^{[4]},b^{[4]}$ and train only the new output layer $W^{[5]},b^{[5]}$. This tends to work better when your dataset is very small.
- Option 2: train all the parameters, but initialize the first four layers from the pre-trained network. This tends to work better when your dataset is a bit larger.

Training on the big dataset first is called supervised pre-training, and the second step on your own data is fine-tuning. You usually don't even need to do the pre-training yourself: researchers often post networks they already trained (sometimes for weeks) online for free download, so you just replace the output layer and fine-tune. GPT-3, BERT and ImageNet models are well-known examples of this pattern.

## Why it works, and its limit

A network trained to spot many kinds of objects learns generic image features in its early layers: the first layer tends to detect edges, the next groups edges into corners, and later layers pick up basic curves and simple shapes. Those features are useful for almost any image task, including digits, so the new network starts from a much better place and needs only a little extra learning. With a model pre-trained on something like a million images, sometimes even around 1,000 images — occasionally as few as 50 — of your own can fine-tune to something decent, though that's not guaranteed for every application.

One restriction: the input type $x$ must match between pre-training and fine-tuning. An image model helps image tasks, audio needs a model pre-trained on audio, and text needs one pre-trained on text.

## Try it yourself

1. You have 200 labeled photos of a rare plant species. Which fine-tuning option would you try first, and why?
2. Why can't you fine-tune an image pre-trained network directly on speech recordings?

## Links

- Previous: [[12 - Adding data]]
- Next: [[14 - Full cycle of a machine learning project]]
