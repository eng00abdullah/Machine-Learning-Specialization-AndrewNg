# Neurons and the brain

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 2 of 17 (7 min) — Arabic version: [[02 - Neurons and the brain - عربي]]

## Where neural networks came from

Neural networks were originally motivated by trying to write software that mimics how the brain learns and thinks. Today's artificial neural networks are very different from how the brain actually works, but some of the biological motivation still shapes how we think about them.

A short history:

- **1950s** — work on neural networks begins.
- **1980s–early 1990s** — they gain popularity again, with real traction in handwritten digit recognition (reading postal codes and dollar amounts on checks).
- **Late 1990s** — they fall out of favor again.
- **From about 2005** — a resurgence, rebranded as **deep learning** (Ng jokes the name just sounds better). Speech recognition was the first big modern win, then computer vision — many people point to the ImageNet moment in 2012 — then text/NLP. Now neural networks are used in climate, medical imaging, online advertising, product recommendations, and much more.

## The biological neuron, simplified

A biological neuron receives electrical impulses through input wires called **dendrites**, does some computation in its cell body, and occasionally sends impulses out through an output wire called the **axon** to other neurons. You do not need to memorize the biology terms.

The artificial version is a very simplified mathematical model: a **neuron** is drawn as a little circle that takes one or more input numbers, does a computation, and outputs a number, which can feed into other neurons. In practice we simulate many neurons at once, grouped so they collectively take in numbers and output numbers.

> [!tip]- Hint
> Do not take the brain analogy too seriously. We have almost no idea how the brain actually works — neuroscientists still make fundamental breakthroughs every few years — so blindly mimicking it is unlikely to get us far. Modern deep learning is driven by engineering principles, not biology. The simplified neuron model is still powerful enough to build excellent algorithms.

## Why now? Data and compute

The classic picture: plot amount of data on the horizontal axis and performance on the vertical axis.

- Over the last two decades, digital data exploded (internet, mobile phones, digital records instead of paper).
- Traditional algorithms like logistic and linear regression **plateau**: feeding them more data barely improves performance. They cannot take advantage of all that data.
- A small neural network does a bit better; a medium one better still; a **very large** neural network trained on lots of data keeps improving — reaching performance on speech, images, and text that older algorithms could not.

This chart shows the idea: traditional ML flattens out, while bigger networks keep climbing as data grows.

![](../Charts/chart-performance-data.png)

The second force was faster hardware, especially **GPUs** — originally built for computer graphics, but very good at the computations neural networks need.

## Try it yourself

1. Why did neural networks take off only in the last decade or so, even though the ideas are decades old?
2. In the simplified model, what does a single artificial neuron do?

## Links

- Previous: [[01 - Welcome]]
- Next: [[03 - Demand Prediction]]
