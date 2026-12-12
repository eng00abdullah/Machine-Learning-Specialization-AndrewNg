# Example of continuous state space applications

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 10 of 18 (6 min) — Arabic version: [[10 - Example of continuous state space applications - عربي]]

## From six states to a continuum

Many robotic control problems, including the lunar lander in this week's practice lab, have continuous state spaces. The simplified Mars rover had a discrete set of states: it could only be in one of six positions. Most real robots are not like that. They can be in any of a huge number of continuous-valued positions.

Imagine the rover could be anywhere along a line, with its position given by a number from 0 to 6 kilometres. Values like 2.7 km or 4.8 km are just as valid as whole numbers. That is already a continuous state space, even though the state is still a single number.

## Example: a self-driving truck

Now consider controlling a car or truck so that it drives smoothly. Its state needs several numbers: its $x$ position, its $y$ position, and its orientation $\theta$, meaning which way it is facing. Assuming it stays on the ground, height does not matter. On top of position and orientation, you also want speeds: how fast $x$ is changing, written $\dot{x}$, how fast $y$ is changing, $\dot{y}$, and how fast the angle is changing, $\dot{\theta}$. Turning at 1 degree per second is very different from turning at 30 or 90 degrees per second, and the policy needs to know which it is.

So instead of one of six possible values, the truck's state is a vector of six numbers:

$$s = (x,\ y,\ \theta,\ \dot{x},\ \dot{y},\ \dot{\theta})$$

Each of these can take any value in its valid range — for instance, $\theta$ runs from 0 to 360 degrees.

The chart below contrasts the discrete rover with continuous examples like this, where the state is a vector of numbers rather than a single label.

![](../Charts/chart-continuous-state.png)

## Example: an autonomous helicopter

A helicopter needs even more. Its position takes three numbers: $x$ (say, north-south), $y$ (east-west), and $z$, its height above the ground. Its orientation takes three more, conventionally called roll, pitch and yaw: is it rolling left or right, pitching forward or back, and which compass direction is it facing? These are written with the Greek letters $\phi$, $\theta$ and $\psi$ in the video's notation for roll, pitch and yaw.

Position and orientation still are not enough to control it. You also need velocities in the $x$, $y$ and $z$ directions, plus angular velocities: how fast roll, pitch and yaw are each changing. Altogether that is a list of 12 numbers, and this is genuinely the kind of state used to control autonomous helicopters. The policy's job is to look at those 12 numbers and decide on an appropriate action.

## The general picture

In a continuous state reinforcement learning problem — a continuous state Markov decision process — the state is not one of a small set of discrete values like 1 to 6. It is a vector of numbers, each of which can take a large range of values. Everything from before still applies: states, actions, rewards, return, policies and $Q(s,a)$. What changes is that there are far too many possible states to list them in a table, which is exactly why the coming algorithm uses a neural network to approximate $Q(s,a)$ instead.

Next we look at the lunar lander, the continuous-state application you will implement in the practice lab.

## Try it yourself

1. Write down the six-number state vector for the truck and say what $\dot{\theta}$ means.
2. Why does the helicopter need 12 numbers in its state rather than just its $x, y, z$ position?

## Links

- Previous: [[09 - Random stochastic environment]]
- Next: [[11 - Lunar lander]]
