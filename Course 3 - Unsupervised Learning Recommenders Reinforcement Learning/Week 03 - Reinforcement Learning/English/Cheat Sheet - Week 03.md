# Cheat Sheet - Week 03: Reinforcement Learning

Course: Unsupervised Learning, Recommenders, Reinforcement Learning (Andrew Ng, Coursera)

## The setup

An agent repeatedly takes an action $a$ in a state $s$, receives a reward $R(s)$, and moves to a new state $s'$. There is no labeled dataset of correct actions — the algorithm has to discover, by trial and error, which actions lead to high total reward. Rewards can be positive or negative, and they often arrive long after the actions that caused them (credit assignment).

Running example (Mars rover): 6 states in a line, actions left/right, rewards $R = [100, 0, 0, 0, 0, 40]$. States 1 and 6 are terminal — reaching one ends the episode. Note the convention: the reward belongs to the state you are in, $R(s)$.

## Return and discount factor

The return is the discounted sum of future rewards:

$$G = R_1 + \gamma R_2 + \gamma^2 R_3 + \gamma^3 R_4 + \dots$$

$\gamma$ (gamma), the discount factor, is a little less than 1 (0.9, 0.99, 0.999 in practice; 0.5 in the rover examples so the numbers stay easy). A reward $t$ steps away is multiplied by $\gamma^t$, so the algorithm is impatient: it prefers sooner rewards, and with negative rewards it prefers to push them as far into the future as possible.

Rover check ($\gamma = 0.5$): from state 4 going left every time, return $= 0 + 0.5(0) + 0.5^2(0) + 0.5^3(100) = 12.5$. Going right instead: $0 + 0.5(0) + 0.5^2(40) = 10$. Left wins even though the 100 is farther away.

## Policy and Q function

A policy $\pi$ maps each state to an action: $\pi(s) = a$. The goal is a policy that maximizes the return.

The state-action value function $Q(s, a)$ is the return you get if you start in state $s$, take action $a$ once, and then behave optimally afterwards. Once you know $Q$, the optimal policy is trivial: in each state, pick $a = \arg\max_a Q(s, a)$.

## Bellman equation

$$Q(s, a) = R(s) + \gamma \max_{a'} Q(s', a')$$

where $s'$ is the state you land in after taking action $a$ in state $s$. If $s$ is terminal, $Q(s, a) = R(s)$ (no future). This one equation is the whole foundation: the value of an action is the reward now plus the discounted value of behaving optimally from the next state.

In a stochastic (random) environment, the same action can lead to different next states, so the return becomes an expected (average) return over the randomness. The Bellman equation then averages over possible $s'$ values.

## Continuous state spaces and deep RL

When the state is a vector of real numbers (helicopter position/velocity/angles, factory sensor readings, lunar lander $x, y, \dot{x}, \dot{y}, \theta, \dot{\theta}$ + leg contacts = 8 numbers, 4 actions), you cannot tabulate $Q$ for every state. Instead train a neural network $Q(s, a; W)$ — a Deep Q-Network (DQN). Two common architectures: input $(s, a)$ output one Q value, or input $s$ only and output Q for all actions at once (the improved architecture, faster because one forward pass gives every action).

## DQN training

Repeat forever:

1. Take actions in the environment (epsilon-greedy, below), storing tuples $(s, a, R(s), s')$.
2. Sample tuples and build supervised training examples: input $x = (s, a)$, target
$$y = R(s) + \gamma \max_{a'} Q(s', a') \qquad \text{(terminal: } y = R(s)\text{)}$$
3. Train the network on $(x, y)$ with mean squared error loss, like ordinary supervised learning.

The target $y$ is computed with the network's own current predictions, which is why the refinements below matter for stability.

## Refinements

- **Epsilon-greedy policy**: with probability $1 - \epsilon$ take the greedy action $\arg\max_a Q(s, a)$ (exploit), with probability $\epsilon$ take a random action (explore). Typical $\epsilon = 0.05$; often start at $\epsilon = 1.0$ (all random) and decay it during training. Pure greediness can lock onto a mediocre action forever because it never tries the alternatives.
- **Mini-batch**: train on small random batches sampled from stored tuples instead of one example at a time — faster (vectorization) and less correlated updates.
- **Soft updates**: keep a separate target network with weights $W^-$ used only to compute $y$, and move it slowly toward the online weights: $W^- \leftarrow \tau W + (1 - \tau) W^-$ with small $\tau$ (e.g. 0.01). This stops the target from chasing its own tail.

## Lunar lander numbers

State: 8 numbers. Actions: do nothing, fire left / main / right engine. Rewards: crash $-100$, soft landing $+100$, landing on the pad $+100$ to $+140$ depending on position, small positive/negative rewards for moving toward/away from the pad, small penalties for firing engines. $\gamma = 0.98$.

## Code check (week03_code.py)

Mars rover, exact Q by value iteration. $\gamma = 0.5$: best actions are left, left, left, right for states 2-5, with $Q(4, \text{left}) = 12.50$ (matches the video). $\gamma = 0.9$: left everywhere, $Q(5, \text{left}) = 65.61$ vs $Q(5, \text{right}) = 36.00$ (matches the video). $\gamma = 0.3$: too impatient — from state 4 it goes right for the nearer 40 ($Q = 3.60$ vs $2.70$). Tabular Q-learning with epsilon-greedy (epsilon decaying 1.0 to 0.05, 20,000 episodes, $\gamma = 0.5$) recovers the exact Q table, max error 0.000.
