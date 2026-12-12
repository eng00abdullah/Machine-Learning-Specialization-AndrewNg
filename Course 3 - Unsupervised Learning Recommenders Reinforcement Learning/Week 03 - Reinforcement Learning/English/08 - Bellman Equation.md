# Bellman Equation

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 8 of 18 (13 min) — Arabic version: [[08 - Bellman Equation - عربي]]

## Why we need an equation for Q(s,a)

If you can compute the state-action value function $Q(s,a)$, picking a good action becomes easy: in every state, just choose the action with the largest $Q(s,a)$. The open question is how to compute those values. In reinforcement learning, the key tool for that is the Bellman equation.

Recall the definition: $Q(s,a)$ is the return if you start in state $s$, take action $a$ once, and then behave optimally from then on. The Bellman equation turns that definition into a relationship between $Q$ values in neighbouring states, which is what later lets us build a learning algorithm.

## Notation: s, a, s' and a'

A few symbols first. Let $s$ be the current state and $R(s)$ the reward for being in that state. In the Mars rover example, $R(1) = 100$, $R(2) = 0$, and so on, with $R(6) = 40$. Let $a$ be the action you take in state $s$. After taking it, you land in a new state, written $s'$ (s prime). For example, from state 4, going left takes you to state 3, so there $s = 4$, $a = \text{left}$ and $s' = 3$. Finally, $a'$ (a prime) is an action you might take next, in state $s'$.

## The Bellman equation

With that notation, the Bellman equation is:

$$Q(s,a) = R(s) + \gamma \max_{a'} Q(s', a')$$

Read it in words: the return from starting in $s$, taking $a$ once and then acting optimally equals the reward you get right away, $R(s)$, plus the discount factor $\gamma$ times the best possible return from the next state $s'$. That best return from $s'$ is $\max_{a'} Q(s',a')$, the largest $Q$ value over all actions available there.

The chart below shows this backup idea: a $Q$ value is built from the immediate reward plus the discounted best $Q$ value in the state you land in.

![](../Charts/chart-bellman-backup.png)

## Checking it on the Mars rover

Take $Q(2, \text{right})$ with $\gamma = 0.5$. The current state is 2, the action is right, so the next state is $s' = 3$. The equation gives $R(2)$ plus $0.5$ times the max of the $Q$ values in state 3, which are 25 and 6.25:

$$Q(2, \text{right}) = 0 + 0.5 \times \max(25, 6.25) = 0 + 0.5 \times 25 = 12.5$$

That matches the $Q$ value we already knew for state 2 going right.

One more: $Q(4, \text{left})$. Starting in state 4 and going left also lands you in state 3, so $s' = 3$ again:

$$Q(4, \text{left}) = R(4) + 0.5 \times \max_{a'} Q(3, a') = 0 + 0.5 \times 25 = 12.5$$

There is one special case. In a terminal state there is no next state $s'$, so the second term disappears and the equation simplifies to:

$$Q(s,a) = R(s) \qquad \text{(terminal state)}$$

That is why the $Q$ values in the terminal states are just 100, 100 on the left and 40, 40 on the right, for the two actions.

## Why the equation makes sense

The best possible return from any state is the max over actions of $Q$ in that state. Renaming $s$ to $s'$ and $a$ to $a'$ does not change anything, so the best possible return from state $s'$ is $\max_{a'} Q(s',a')$. Keeping that in mind helps with the intuition.

Now think about the sequence of rewards. If you start in $s$, take $a$, and then act optimally, the return is the discounted sum $R_1 + \gamma R_2 + \gamma^2 R_3 + \dots$ until the terminal state. The Bellman equation splits that sum into two pieces. The first piece is $R(s)$, the reward you get immediately — sometimes called the immediate reward, which is $R_1$. For the rest, factor out one $\gamma$:

$$R_1 + \gamma \left( R_2 + \gamma R_3 + \gamma^2 R_4 + \dots \right)$$

Inside the brackets is exactly the return you would get if you started from the next state $s'$, since from there the rewards you see are $R_2, R_3, R_4, \dots$ And because the definition of $Q(s,a)$ says you behave optimally after the first action, that bracketed quantity should be the best possible return from $s'$, namely $\max_{a'} Q(s',a')$. Put the pieces back together and you get $R(s) + \gamma \max_{a'} Q(s',a')$, which is the Bellman equation.

The same split shows up in the concrete example. $Q(4,\text{left})$ corresponds to rewards 0 in state 4, 0 in state 3, 0 in state 2, then 100, giving a return of 12.5. Bellman breaks it into $R(4) = 0$ plus $0.5$ times the optimal return from state 3, where the rewards ahead are 0, then 0, then 100. So $Q(4,\text{left}) = R(4) + 0.5 \max_{a'} Q(3,a')$.

If the algebra feels a bit tangled, that is fine. The high-level idea to keep is: total return = reward right now + $\gamma$ times the return from the next state. You can apply the equation and get correct results even before every step of the derivation feels obvious, and it is this equation that the learning algorithm in the coming videos is built on.

Next there is an optional video on stochastic environments, where actions do not always have exactly the effect you intended, and after that we start developing the learning algorithm itself.

## Try it yourself

1. Using $\gamma = 0.5$ and the state 3 values $Q(3,\text{left}) = 25$, $Q(3,\text{right}) = 6.25$, compute $Q(2,\text{right})$ and $Q(4,\text{left})$ from the Bellman equation and explain why they come out equal.
2. Why does the Bellman equation reduce to $Q(s,a) = R(s)$ in a terminal state?

## Links

- Previous: [[07 - State-action value function example]]
- Next: [[09 - Random stochastic environment]]
