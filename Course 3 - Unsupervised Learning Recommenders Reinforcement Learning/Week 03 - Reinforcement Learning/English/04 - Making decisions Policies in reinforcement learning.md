# Making decisions Policies in reinforcement learning

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 4 of 18 (3 min) — Arabic version: [[04 - Making decisions Policies in reinforcement learning - عربي]]

This short video formalises how a reinforcement learning algorithm picks actions. The key term is the **policy**.

## Many ways to choose actions

In the Mars rover example there are many possible strategies. The rover could always head for whichever reward is nearer. It could always go for the larger reward, the $100$ on the left. It could always go for the smaller reward, which does not sound wise but is still an option. Or it could go left in general, except when it is just one step away from the smaller reward, in which case it takes that one — the mixed behaviour from the last video that gave good returns from every state.

All of these are different rules for deciding what to do in each state. We need a name and a notation for such a rule.

## The policy π

A **policy**, written with the Greek letter pi, $\pi$, is a function that takes a state $s$ as input and outputs the action $a$ to take in that state:

$$a = \pi(s)$$

For the mixed strategy above, the policy says: in state 2 go left, in state 3 go left, in state 4 go left, and in state 5 go right. So $\pi(2) = \text{left}$, $\pi(3) = \text{left}$, $\pi(4) = \text{left}$ and $\pi(5) = \text{right}$. Applying $\pi$ to whatever state you are in tells you what to do there.

## The goal of reinforcement learning

With this notation, the goal of reinforcement learning can be stated precisely:

> Find a policy $\pi$ that tells you what action to take in every state, so as to maximise the return.

That is the whole problem. Everything else this week — the value functions, the Bellman equation, the algorithms — is machinery for finding this policy.

The word "policy" is maybe not the most descriptive name; something like "controller" might feel more natural. But policy is the standard term everyone in reinforcement learning uses, so it is worth getting used to.

We have now covered quite a few concepts: states, actions, rewards, the discount factor, the return and policies. The next video reviews them together and shows how the same formalism describes other applications, before we start building algorithms to find a good policy.

## Try it yourself

1. Write down the policy $\pi(s)$ for the strategy "always go right", for states 2, 3, 4 and 5. Using the returns from the last video, is this a good policy?
2. In your own words, what is the goal of reinforcement learning, stated using the words policy and return?

## Links

- Previous: [[03 - The Return in reinforcement learning]]
- Next: [[05 - Review of key concepts]]
