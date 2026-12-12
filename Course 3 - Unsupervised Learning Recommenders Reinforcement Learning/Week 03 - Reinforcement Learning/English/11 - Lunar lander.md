# Lunar lander

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 11 of 18 (6 min) — Arabic version: [[11 - Lunar lander - عربي]]

## The task

The lunar lander is a simulated vehicle descending toward the surface of the moon, a bit like a small video game that reinforcement learning researchers have used a lot. You are in command of it as it approaches the surface, and your job is to fire the thrusters at the right times so that it lands safely on the landing pad, between the two yellow flags. Done well, it touches down gently in the pad. Done badly, it crashes into the surface.

## Actions

On every time step there are four possible actions:

- do nothing, and let inertia and gravity pull the lander toward the surface
- fire the left thruster, which tends to push the lander to the right
- fire the main engine, thrusting downward from the bottom
- fire the right thruster, which pushes the lander to the left

For short, these are called nothing, left, main and right. The whole problem is choosing among these four, step after step, so the lander ends up safely between the flags.

## State

The state is a vector of eight numbers. First, position $x$ and $y$: how far left or right it is, and how high up. Then velocities $\dot{x}$ and $\dot{y}$: how fast it is moving horizontally and vertically. Then the angle $\theta$, how far it is tilted left or right, and the angular velocity $\dot{\theta}$. Finally there are two variables, $l$ and $r$, for whether the left leg and the right leg are touching the ground. Unlike the other six numbers, $l$ and $r$ are binary, taking only the values 0 or 1. They are included because a small difference in positioning makes a big difference to whether the lander has actually landed.

$$s = (x,\ y,\ \dot{x},\ \dot{y},\ \theta,\ \dot{\theta},\ l,\ r)$$

The chart below shows the lander's state vector together with the main rewards that shape its behaviour.

![](../Charts/chart-lunar-lander.png)

## Rewards

The reward function is moderately complex, and each piece is there to encourage or discourage something specific:

- Reaching the landing pad gives a reward between 100 and 140, depending on how well centred it is on the pad.
- Moving closer to the pad gives a positive reward, and drifting away gives a negative one, so there is guidance even before landing.
- Crashing gives a large $-100$.
- A soft landing gives $+100$, and each leg that gets grounded gives an extra $+10$.
- Firing thrusters costs a little, to discourage wasting fuel: $-0.3$ each time the main engine fires, and $-0.03$ for the left or right side thrusters.

The designers clearly thought about exactly what behaviour they wanted and encoded it in this reward function: more of the good outcomes, fewer crashes and less wasted fuel. This is typical when you build your own reinforcement learning application — specifying the reward takes some thought. But it is still much easier than specifying the exact right action in every possible state, which would be far harder here.

## The goal

Putting it together, the goal is to learn a policy $\pi$ that, given a state $s$, picks an action $a = \pi(s)$ so as to maximise the return, the sum of discounted rewards. For the lunar lander a fairly large discount factor is used, $\gamma = 0.985$, close to 1, so rewards many steps in the future still matter.


## Try it yourself

1. List the eight numbers in the lunar lander state, and say which two are binary.
2. Why does the reward function give $-0.3$ for firing the main engine and $-0.03$ for a side thruster, instead of 0?

## Links

- Previous: [[10 - Example of continuous state space applications]]
- Next: [[12 - Learning the state-value function]]
