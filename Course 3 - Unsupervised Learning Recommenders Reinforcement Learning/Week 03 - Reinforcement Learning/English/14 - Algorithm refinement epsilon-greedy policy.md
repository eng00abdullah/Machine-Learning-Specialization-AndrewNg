# Algorithm refinement epsilon-greedy policy

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 14 of 18 (9 min) — Arabic version: [[14 - Algorithm refinement epsilon-greedy policy - عربي]]

## Acting while you are still learning

The training loop has a step where the lander actually takes actions and collects experience. Early on, our estimate of $Q(s,a)$ is poor — if it were already good, learning would be finished. So there is a real question here: how do you choose actions while the thing guiding those choices is still unreliable?

Choosing completely at random is one extreme, and it will often pick bad actions. The other natural option, call it option 1, is to always trust the current estimate and pick the action with the largest $Q(s,a)$, doing the best you can with what you currently believe. That works reasonably, but it has a failure mode worth understanding.

## Why always greedy can get stuck

Suppose the network parameters happen to be initialized so that $Q(s,\text{main})$ comes out very low in every state — the algorithm starts out believing firing the main thruster is never worthwhile. Under option 1 it will then never fire the main thruster, because some other action always looks better. And because it never tries it, it never collects the experience that would show the main thruster is sometimes exactly what is needed. A random initial prejudice becomes permanent, simply because the policy never tests it.

## The epsilon-greedy rule

Option 2 fixes this by mostly following the estimate, but occasionally acting at random. With $\varepsilon = 0.05$, for example, the lander picks the action maximizing $Q(s,a)$ with probability $0.95$, and picks an action uniformly at random with probability $0.05$:

$$a = \begin{cases} \arg\max_a Q(s,a) & \text{with probability } 1-\varepsilon \\ \text{a random action} & \text{with probability } \varepsilon \end{cases}$$

Those occasional random moves mean every action keeps getting tried in various states, so the network can correct its own early misconceptions instead of being trapped by them. This is the epsilon-greedy policy, and it is the standard way of choosing actions during learning.

The name is admittedly confusing: with $\varepsilon = 0.05$ you are greedy 95% of the time, not 5%. Something like "$(1-\varepsilon)$-greedy" would describe it better, but the historical name stuck, and $\varepsilon$ refers to the fraction of time spent exploring.

## Exploration versus exploitation

The random steps are called exploration: trying something that may not look best in order to learn more about it. Taking the action with the highest $Q(s,a)$ is called a greedy action, or exploitation — using what you have learned so far to get the best return you can. (The word exploitation here is just old reinforcement learning terminology for making use of your knowledge.) Balancing how often to explore against how often to exploit is the exploration–exploitation trade-off, and epsilon-greedy is the simplest way to strike that balance.

A common trick is to change $\varepsilon$ over time: start high and gradually decrease it. In the lunar lander exercise you might begin with $\varepsilon = 1.0$, acting completely at random while the estimates mean nothing, and decay it down to about $0.01$, so that eventually the lander acts greedily 99% of the time and only rarely does something random. The lab code shows one way to schedule this decay.

The chart below sketches how epsilon typically decays during training, shifting the balance from exploration early on to exploitation later.

![](../Charts/chart-epsilon-greedy.png)

## A warning about hyperparameters

With the improved architecture and an epsilon-greedy policy, the algorithm already works fairly well on the lunar lander. But reinforcement learning is noticeably more finicky about hyperparameters than supervised learning. In supervised learning a learning rate that is a bit too small might make training take three times as long — annoying, not fatal. In reinforcement learning, a poorly chosen $\varepsilon$ or another parameter can make learning take ten or a hundred times as long. These algorithms are simply less mature, and tuning them can be genuinely frustrating. The practice lab gives sensible parameter values so you can get the lander working without too much of that pain.

The next video is optional: it covers two further refinements, mini-batches and soft updates, that make the algorithm faster and more reliable.

## Try it yourself

1. If $\varepsilon = 0.05$ and the lander takes 200 actions, roughly how many of them do you expect to be random exploration steps?
2. Explain in your own words how an always-greedy policy could permanently avoid an action that is actually good, and how epsilon-greedy prevents that.

## Links

- Previous: [[13 - Algorithm refinement Improved neural network architecture]]
- Next: [[15 - Algorithm refinement Mini-batch and soft updates]]
