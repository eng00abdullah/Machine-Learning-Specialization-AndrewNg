# Example Recognizing Images

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 4 of 17 (7 min) — Arabic version: [[04 - Example Recognizing Images - عربي]]

## The setup: a million numbers in, an identity out

Face recognition: input a picture, output the identity of the person. A 1000×1000 pixel image is stored as a 1000×1000 grid (matrix) of pixel intensity values from 0 to 255 — e.g. 197 for the top-left pixel, 185 for the next one, down to 214 in the lower right corner. Unrolled into a vector, that is a **million** numbers (1000 × 1000). The problem: train a neural network that takes this million-number feature vector and outputs who the person is.

The network: input image → first hidden layer → second hidden layer → third hidden layer → output layer estimating the probability of each identity.

## What the hidden layers learn

If you train such a network on many face pictures and visualize what the hidden neurons are detecting, you typically find a hierarchy:

- **First hidden layer:** neurons looking for short lines / edges at various orientations (a vertical edge, a slanted edge, and so on), in small windows of the image.
- **Second hidden layer:** neurons grouping those little edge segments into **parts of faces** — one detects an eye in a certain position, another the corner of a nose, another the bottom of an ear. These look at bigger windows.
- **Third hidden layer:** neurons aggregating face parts into larger, coarser **whole face shapes**. These look at even bigger windows.

This schematic shows the hierarchy: edges first, then parts, then whole shapes.

![](../Charts/chart-face-layers.png)

The remarkable part: **nobody told the network to do this.** No one said "look for edges in layer 1, eyes and noses in layer 2, face shapes in layer 3." The network figures out these feature detectors by itself, from data.

## Same algorithm, different data, different features

Train the same learning algorithm on lots of car pictures instead, and it learns edges in the first layer (pretty similar), then parts of cars in the second layer, then more complete car shapes in the third. Just by feeding it different data, the network automatically learns very different features for whatever task it is trained on.

Later this week you will build a neural network yourself for handwritten digit recognition. Next, we get concrete about the mathematics of a single layer.

## Try it yourself

1. Why does a 1000×1000 image become a feature vector of a million numbers?
2. What does each of the three hidden layers typically learn in the face example, and who decided that?

## Links

- Previous: [[03 - Demand Prediction]]
- Next: [[05 - Neural network layer]]
