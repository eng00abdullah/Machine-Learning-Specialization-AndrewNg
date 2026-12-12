# Larger neural network example

Course: Advanced Learning Algorithms — Week 02: Neural Network Training
Video 15 of 15 (9 min, optional) — Arabic version: [[15 - Larger neural network example - عربي]]

## Backprop on a two-layer network (optional)

Same idea, slightly bigger network: one hidden unit, one output unit, ReLU activations, single example $x=1$, $y=5$, parameters $w_1=2$, $b_1=0$, $w_2=3$, $b_2=1$.

Forward propagation:

$$a_1 = g(w_1 x + b_1) = g(2) = 2, \qquad a_2 = g(w_2 a_1 + b_2) = g(7) = 7, \qquad J = \tfrac12(a_2-y)^2 = \tfrac12(2)^2 = 2$$

As a computation graph: $t_1=w_1x$, $z_1=t_1+b_1$, $a_1=g(z_1)$, $t_2=w_2a_1$, $z_2=t_2+b_2$, $a_2=g(z_2)$, $J=\tfrac12(a_2-y)^2$. Both $z$'s are positive, so ReLU acts as identity here.

Backprop right to left gives $\partial J/\partial a_2 = 2$, $\partial J/\partial z_2 = 2$, $\partial J/\partial b_2 = 2$, $\partial J/\partial t_2 = 2$, and continuing back, $\partial J/\partial w_1 = 6$. Spot-check that last one: $w_1=2.001 \Rightarrow a_1=2.001 \Rightarrow a_2=3(2.001)+1=7.003 \Rightarrow J=\tfrac12(2.003)^2=2.006005$, up by about $6\epsilon$. Correct.

The alternative — nudging each parameter one at a time and redoing forward propagation — costs $n\times p$ steps. Backprop gets all derivatives in about $n+p$. Frameworks automate this with **autodiff** (automatic differentiation) on the computation graph, which is why you no longer derive backprop equations by hand the way researchers did before TensorFlow/PyTorch. The calculus bar for using neural networks is lower than it used to be.

## Try it yourself

1. Compute $\partial J/\partial w_2$ by the nudge method ($\epsilon=0.001$).
2. What is autodiff, in one sentence?

## Links

- Previous: [[14 - Computation graph]]
