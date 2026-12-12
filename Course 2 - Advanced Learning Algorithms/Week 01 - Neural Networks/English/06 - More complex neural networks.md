# More complex neural networks

Course: Advanced Learning Algorithms — Week 01: Neural Networks
Video 6 of 17 (9 min) — Arabic version: [[06 - More complex neural networks - عربي]]

## Counting layers

The running example now has layers 1, 2, 3 as hidden layers and layer 4 as the output layer, with the input as layer 0. By convention, when we say a network "has four layers," we count the hidden layers plus the output layer — **not** the input layer.

## Zoom into layer 3

Layer 3 inputs $\vec{a}^{[2]}$ (computed by layer 2) and outputs $\vec{a}^{[3]}$. If it has three units with parameters $(\vec{w}^{[3]}_1, b^{[3]}_1)$, $(\vec{w}^{[3]}_2, b^{[3]}_2)$, $(\vec{w}^{[3]}_3, b^{[3]}_3)$, it computes

$$a^{[3]}_1 = g\left(\vec{w}^{[3]}_1 \cdot \vec{a}^{[2]} + b^{[3]}_1\right), \quad a^{[3]}_2 = g\left(\vec{w}^{[3]}_2 \cdot \vec{a}^{[2]} + b^{[3]}_2\right), \quad a^{[3]}_3 = g\left(\vec{w}^{[3]}_3 \cdot \vec{a}^{[2]} + b^{[3]}_3\right)$$

Notice the pattern in $\vec{w}^{[3]}_1 \cdot \vec{a}^{[2]}$: the parameters carry superscript $[3]$ because they belong to layer 3, while the activations carry $[2]$ because they are the output of layer 2, which became layer 3's input.

Quick self-check from the video: the activation of the **second** neuron in layer 3 is

$$a^{[3]}_2 = g\left(\vec{w}^{[3]}_2 \cdot \vec{a}^{[2]} + b^{[3]}_2\right)$$

— same subscript 2 and superscript $[3]$ for this neuron's parameters, and the input is the whole vector $\vec{a}^{[2]}$, not a single number like $a^{[2]}_2$.

## The general formula

For an arbitrary layer $l$ and unit $j$:

$$a^{[l]}_j = g\left(\vec{w}^{[l]}_j \cdot \vec{a}^{[l-1]} + b^{[l]}_j\right)$$

- Superscript $[l]$ = layer $l$; subscript $j$ = unit (neuron) $j$ in that layer. "Unit" and "neuron" are used interchangeably.
- The dot product is with $\vec{a}^{[l-1]}$, the previous layer's activations.
- $g$ is called the **activation function** because it outputs the activation value. So far $g$ is always the sigmoid; next week other activation functions can be plugged in its place.

One last piece of notation: give the input vector $\vec{x}$ a second name, $\vec{a}^{[0]}$. Then the same formula works for layer 1 too: $\vec{a}^{[1]}$ is computed from $\vec{a}^{[0]} = \vec{x}$.

With this, you can compute any layer's activations from the previous layer's activations and the parameters. Next: putting it together into the inference algorithm.

## Try it yourself

1. A network has an input layer, two hidden layers, and an output layer. How many layers do we say it has?
2. Write the formula for the activation of unit 5 in layer 2, and say what each index means.

## Links

- Previous: [[05 - Neural network layer]]
- Next: [[07 - Inference making predictions (forward propagation)]]
