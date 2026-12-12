# State-action value function definition

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 6 of 18 (11 min) — Arabic version: [[06 - State-action value function definition - عربي]]

When we start building reinforcement learning algorithms later this week, there is one key quantity they will try to compute: the **state-action value function**. This video defines it and shows why it is so useful.

## Definition of Q(s, a)

The state-action value function is written with the capital letter $Q$. It takes a state $s$ and an action $a$, and $Q(s, a)$ is defined as:

> The return you get if you start in state $s$, take action $a$ just once, and then behave optimally after that.

"Behave optimally after that" means that from the next state onwards you take whatever actions lead to the highest possible return. So $Q(s, a)$ answers the question: how good is it to take this one action here, assuming I play perfectly from then on?

There is something a little strange, almost circular, about this definition. If we already knew the optimal behaviour — the best action in every state — we would already have the optimal policy, so why compute $Q$ at all? That is a fair concern. The resolution comes later: the algorithms we will see can compute $Q(s, a)$ even before knowing the optimal policy. For now, just take the definition as it is.

## Computing Q for the Mars rover

Recall the good policy for the rover with $\gamma = 0.5$: go left from states 2, 3 and 4, and go right from state 5. This is in fact the optimal policy for this problem, so "behave optimally afterwards" means following it. Let us compute a few values.

**$Q(2, \text{right})$.** Start in state 2 and go right, landing in state 3. Then behave optimally: left to state 2, left to state 1. The rewards are $0$ in state 2, $0$ in state 3, $0$ back in state 2, and $100$ in state 1. So:

$$Q(2, \text{right}) = 0 + 0.5 \times 0 + 0.5^2 \times 0 + 0.5^3 \times 100 = 12.5$$

Note that $Q$ passes no judgement on whether the action is a good idea. Going right from state 2 is actually not a great move, but $Q$ just faithfully reports the return you would get if you did it once and then played optimally.

**$Q(2, \text{left})$.** Go left from state 2 straight to the terminal state 1. The rewards are $0$ then $100$:

$$Q(2, \text{left}) = 0 + 0.5 \times 100 = 50$$

**$Q(4, \text{left})$.** Go left from state 4, then keep following the optimal policy left through states 3 and 2 to state 1. The rewards are $0, 0, 0, 100$:

$$Q(4, \text{left}) = 0 + 0.5 \times 0 + 0.5^2 \times 0 + 0.5^3 \times 100 = 12.5$$

Carrying out the same exercise for every state and both actions gives the full table. In the terminal states it does not matter what you do, you just collect the terminal reward, $100$ in state 1 and $40$ in state 6.

| State | $Q(s, \text{left})$ | $Q(s, \text{right})$ |
|---|---|---|
| 1 (terminal) | 100 | 100 |
| 2 | 50 | 12.5 |
| 3 | 25 | 6.25 |
| 4 | 12.5 | 10 |
| 5 | 6.25 | 20 |
| 6 (terminal) | 40 | 40 |

Because the function is almost always denoted $Q$, it is also called simply the **Q function**. The two names mean the same thing.

## Why Q gives us the optimal policy

Here is the payoff. Look at state 2: going left gives $Q = 50$, which is the best return achievable from that state. In state 3, left again gives the higher value. In state 4, left gives $12.5$ against $10$ for right, and $12.5$ is the best return you can hope for from state 4. In state 5, right gives $20$, the higher value there.

In general, the best possible return from a state $s$ is the largest value of $Q(s, a)$ over the actions $a$:

$$\text{best return from } s = \max_a Q(s, a)$$

And the action that achieves it is the one you should take. So if we can compute $Q(s, a)$ for every state and every action, picking actions becomes easy: in state $s$, choose the action $a$ that maximises $Q(s, a)$. That defines the optimal policy:

$$\pi(s) = \arg\max_a Q(s, a)$$

The intuition is direct. $Q(s, a)$ is the total return from taking action $a$ now and behaving optimally afterwards. To earn the biggest possible return, you want the first action that leads to the biggest total — exactly the action with the largest $Q$ value.

## A note on notation

If you read reinforcement learning literature, you may see this written as $Q^*$ (Q-star) and called the optimal Q function. That refers to exactly the function defined here. It is not something you need to worry about for this course, but it is good to recognise.

So the plan for the rest of the week is clear: find a way to compute $Q(s, a)$ for all states and actions, despite the slightly circular definition, and then read the optimal policy off it by taking the max. The next video looks at more examples of what these $Q$ values look like.

## Try it yourself

1. Verify two entries from the table: compute $Q(3, \text{right})$ and $Q(5, \text{left})$ from scratch, writing out the reward sequences. You should get $6.25$ for both.
2. Using the table, what is the best possible return from state 5, and which action achieves it? How does this give the policy $\pi(5)$?

## Links

- Previous: [[05 - Review of key concepts]]
- Next: [[07 - State-action value function example]]
