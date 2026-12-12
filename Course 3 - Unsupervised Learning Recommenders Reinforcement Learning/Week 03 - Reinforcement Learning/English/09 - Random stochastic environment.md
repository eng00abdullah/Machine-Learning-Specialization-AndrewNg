# Random stochastic environment

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 9 of 18 (9 min, optional) — Arabic version: [[09 - Random stochastic environment - عربي]]

## When actions do not always work

So far, taking an action has reliably done what you intended: command the Mars rover to go left and it goes left. In many real applications the outcome is less dependable. A rock slide, a slippery surface, wind pushing a robot off course, or wheels slipping can all make it end up somewhere slightly different from where you told it to go. A stochastic environment is the generalisation of the framework that models this randomness. This video is optional, but it is a natural extension of what we have built.

Keep the Mars rover, but add a misstep. Suppose that when you command it to go left, it succeeds 90% of the time, yet 10% of the time it slips and goes right instead. From state 4, commanding left gives a 0.9 chance of ending in state 3 and a 0.1 chance of ending in state 5. Commanding right is symmetric: 0.9 chance of state 5, 0.1 chance of state 3. The action no longer determines the next state; it only changes the probabilities.

## The same policy, different reward sequences

Consider a policy that goes left in states 2, 3 and 4, and tries to go right in state 5. Start in state 4 and follow it. One run might be lucky: left to state 3, left to state 2, left to state 1, giving rewards 0, 0, 0, 100.

Run exactly the same policy again and it may go differently. From state 4 you get to state 3, but there a slip sends you back to state 4 instead of on to state 2. Then left, left, left eventually reaches the 100, but the reward sequence is longer: 0, 0, 0, 0, 0, 100 in effect, following the path 4, 3, 4, 3, 2, 1.

A third run could be unlucky on the very first step: commanding left from state 4 slips you into state 5, where the policy says go right, and that succeeds into state 6. The rewards are then 0, 0, 40.

The chart below summarises this: under randomness, what matters is the expected, average return over many possible runs rather than one particular sequence.

![](../Charts/chart-stochastic.png)

## Maximise the expected return

Because the return is random, maximising it directly does not quite make sense. Instead, we maximise its average. If you ran the same policy a thousand, a hundred thousand, or a million times, you would collect many different discounted reward sums, and their average is called the expected return. In statistics, "expected" is just another word for average. The notation is:

$$\mathbb{E}\left[ R_1 + \gamma R_2 + \gamma^2 R_3 + \dots \right]$$

The job of the reinforcement learning algorithm is then to choose a policy $\pi$ that maximises this expected sum of discounted rewards. In short: in a stochastic Markov decision process, pick actions so as to maximise the expected return.

## Bellman equation with an expectation

Randomness also modifies the Bellman equation slightly. The deterministic version was $Q(s,a) = R(s) + \gamma \max_{a'} Q(s',a')$. Now the next state $s'$ is random — from state 3, commanding left might land you in state 2 or in state 4 — so we average over where you might end up:

$$Q(s,a) = R(s) + \gamma \, \mathbb{E}\left[ \max_{a'} Q(s', a') \right]$$

In words, $Q(s,a)$ is the immediate reward plus $\gamma$ times what you expect, on average, to get from the future. The structure is the same as before; only the averaging over the random next state is new.

## What missteps do to the values

You can see the effect in the optional lab by setting the misstep probability to 0.1 and rerunning it. The optimal returns and the $Q$ values come out a little lower than in the deterministic case, because you simply cannot control the rover as well. Push the misstep probability up to 0.4 — the rover only goes where you commanded 60% of the time — and the values drop further still, since your degree of control has decreased again. Trying a few values yourself is a good way to feel how randomness eats into the achievable return.

Up to now everything has used the small Mars rover with just six states. Many practical problems have far more states, and in the next video we generalise to continuous state spaces.

## Try it yourself

1. From state 4, you command the rover to go left with a misstep probability of 0.1. What are the possible next states and their probabilities?
2. Why do we maximise the expected return, $\mathbb{E}[R_1 + \gamma R_2 + \dots]$, rather than the return itself in a stochastic environment?

## Links

- Previous: [[08 - Bellman Equation]]
- Next: [[10 - Example of continuous state space applications]]
