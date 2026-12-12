# Demand Prediction

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 3 of 17 (8 min) — Arabic version: [[03 - Demand Prediction - عربي]]

## One neuron = one logistic regression unit

Example: you sell T-shirts and want to predict whether a T-shirt will be a **top seller** (yes/no). Retailers use this to plan inventory and marketing. Start with one input feature, the price $x$. Logistic regression would fit a sigmoid and output

$$a = \frac{1}{1 + e^{-(wx + b)}}$$

The output is now called $a$, for **activation** — a neuroscience term for how much a neuron is sending a high output to the neurons downstream of it. This logistic regression unit is a very simplified model of a single neuron: a tiny computer whose only job is to take in a number (or a few numbers) and output a number — here, the probability of being a top seller.

This diagram shows that single neuron: price goes in, the probability comes out.

![](../Charts/chart-neuron.png)

Building a neural network is then just taking a bunch of these neurons and wiring them together.

## Four features, three hidden neurons

Now use four features: **price**, **shipping cost**, **marketing**, and **material quality**. Whether a T-shirt becomes a top seller plausibly depends on three intermediate factors, so create one neuron for each:

- **Affordability** — mainly a function of price + shipping cost.
- **Awareness** — mainly a function of marketing.
- **Perceived quality** — mainly a function of price and material quality (an expensive shirt is often perceived as high quality).

The outputs of these three neurons feed into one more neuron that outputs the probability of being a top seller.

## Layers, activations, hidden layer

- A **layer** is a grouping of neurons that take the same or similar inputs and output a few numbers together. A layer can have many neurons or just one.
- The three middle neurons form a layer; the single final neuron is the **output layer**. The list of input features is the **input layer** — just a list of numbers.
- The numbers a layer outputs (affordability, awareness, perceived quality, and the final probability) are its **activations**.
- The middle layer is called a **hidden layer**: in the training set you observe $x$ and $y$, but nobody tells you the correct values of affordability, awareness, and perceived quality. Those values are hidden.

In practice, every neuron in a layer gets access to **every** value from the previous layer — you do not hand-pick which inputs each neuron sees. If affordability only needs price and shipping, the network can learn parameters that ignore marketing and material. Writing the four features as a vector $x$, the network is just: input vector → hidden layer outputs a vector of 3 activations → output layer outputs 1 number.

This diagram shows the full network with every input wired to every hidden neuron.

![](../Charts/chart-demand-network.png)

## The key intuition: learned features

Cover up the left half of the diagram. What remains is plain logistic regression — but instead of the original features (price, shipping, marketing), it uses affordability, awareness, and perceived quality, which are hopefully more predictive.

So one way to think of a neural network: **logistic regression that learns its own features.** In Course 1 you did feature engineering by hand (e.g. frontage × depth = lot size). A neural network learns its own features instead of you engineering them manually — and you do not even need to decide in advance what the hidden units should compute. When trained on data, it figures that out by itself. That is what makes neural networks so powerful.

## More layers = architecture choices

You can stack more hidden layers: e.g. input → hidden layer of 3 units → hidden layer of 2 units → output, or three hidden layers in a row. Choosing how many hidden layers and how many units per layer is choosing the network's **architecture**, and it affects performance; later in the course you get tips for choosing it. (In some literature this kind of multi-layer network is called a **multilayer perceptron**.)

## Try it yourself

1. Why is the middle layer called "hidden"?
2. In what sense is a neural network "logistic regression that learns its own features"?

## Links

- Previous: [[02 - Neurons and the brain]]
- Next: [[04 - Example Recognizing Images]]
