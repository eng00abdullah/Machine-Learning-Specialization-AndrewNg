# Algorithm refinement Improved neural network architecture

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 13 of 18 (3 min) — Arabic version: [[13 - Algorithm refinement Improved neural network architecture - عربي]]

## The problem with the first design

In the previous video the network took both the state and one action as input and produced a single number, $Q(s,a)$. For the lunar lander that meant 12 input numbers. The trouble is practical: in any given state there are four possible actions, so to find which one looks best you would have to run the network four separate times, once per action, and then compare the four answers. Doing that at every single state is wasteful.

Most DQN implementations avoid this by changing the network's shape.

## One network, all four Q-values at once

The improved design feeds in only the state: 8 numbers describing the lander. The state passes through two hidden layers of 64 units each, and the output layer now has four units instead of one. Those four outputs are meant to be, in order, $Q(s,\text{nothing})$, $Q(s,\text{left})$, $Q(s,\text{main})$ and $Q(s,\text{right})$.

So a single forward pass gives you the estimated value of every action in that state:

$$Q(s,\cdot) = \big[\,Q(s,\text{nothing}),\; Q(s,\text{left}),\; Q(s,\text{main}),\; Q(s,\text{right})\,\big]$$

Picking the best action is then just taking the largest of the four numbers. One inference instead of four, every time.

## It also speeds up the Bellman target

The same saving shows up inside training. The Bellman equation needs the term $\max_{a'} Q(s',a')$ for the next state $s'$, multiplied by $\gamma$ and added to the reward. With the new architecture you run the network once on $s'$, get all four $Q(s',a')$ values together, and simply take their maximum to build the target for the right-hand side of the equation.

The learning rule does not change; the quantities we keep asking for just come out in one go. This is the architecture used in the practice lab.

The next refinement is about behaviour rather than architecture: while the estimates are still poor, how should the lander choose its actions? That is the epsilon-greedy policy in the next video.

## Try it yourself

1. With the old design, how many forward passes are needed to choose an action in one state of the lunar lander, and how many with the new design?
2. If a problem had 6 possible actions instead of 4, what would change in the new network, and what would stay the same?

## Links

- Previous: [[12 - Learning the state-value function]]
- Next: [[14 - Algorithm refinement epsilon-greedy policy]]
