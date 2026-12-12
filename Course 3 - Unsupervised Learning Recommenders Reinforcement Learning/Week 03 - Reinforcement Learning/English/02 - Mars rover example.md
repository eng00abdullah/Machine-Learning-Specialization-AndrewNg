# Mars rover example

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 2 of 18 (7 min) — Arabic version: [[02 - Mars rover example - عربي]]

A helicopter is complicated, so to formalise reinforcement learning we use a much simpler example inspired by a Mars rover. The rover can be in one of six positions in a row. Its position is its **state**, and we number the states 1 to 6 from left to right. In the example the rover starts in state 4.

## States, rewards and actions

The rover was sent to Mars to do science: drill into rock, run a spectrometer, take pictures, and so on. State 1, on the far left, has a very interesting surface that scientists would love it to sample. State 6, on the far right, is also interesting, but less so. The states in between do not have much interesting science.

We express how valuable each state is through the **reward**. The reward in state 1 is $100$, the reward in state 6 is $40$, and the reward in states 2, 3, 4 and 5 is $0$:

$$R(s) = \begin{cases} 100 & s = 1 \\ 40 & s = 6 \\ 0 & \text{otherwise} \end{cases}$$

At each step the rover chooses one of two **actions**: go left, or go right. The question the algorithm has to answer is simply: which way should it go?

The picture below shows the six states in a line, with the reward attached to each one.

![](../Charts/chart-mars-rover.png)

## Terminal states

One assumption: when the rover reaches state 1 or state 6, the day ends. These are called **terminal states**. The rover collects the reward there — $100$ or $40$ — and then nothing happens after that, maybe because it ran out of fuel or time for the day. It does not keep earning rewards afterwards.

## A few possible behaviours

Starting from state 4 and always going left, the rover visits states 4, 3, 2 and finally 1. The rewards along the way are $0$, $0$, $0$ and then $100$ at the terminal state.

Starting from state 4 and always going right instead, it visits states 4, 5 and 6, collecting rewards $0$, $0$ and then $40$. So going right gets a smaller reward, but reaches it in fewer steps. Which is better? That trade-off is exactly what the next video's idea, the return, will let us measure.

The rover could also waste time: go right from state 4 to state 5, change its mind, and then head left through states 4, 3 and 2 to state 1. It still eventually gets the $100$, but it took extra steps to get there. That is a possible choice, just probably not a good one, and hopefully the algorithm will not pick it.

## The four core quantities

At every time step, the same pattern repeats. The robot is in some state $s$, it chooses an action $a$, it receives the reward $R(s)$ associated with that state, and as a result of the action it moves to a new state, written $s'$ (s-prime). For example, in state 4 taking the action "go left" gives the reward $0$ that belongs to state 4, and the next state is state 3.

One detail worth being careful about: the reward $R(s)$ belongs to the state you are currently in, not to the state you move to. In the example above, the $0$ is state 4's reward, even though the rover ends up in state 3.

These four things — state, action, reward and next state — are the core elements that reinforcement learning algorithms look at when deciding how to act. Almost everything later in the week is built on them.

So now we have the formalism. But we still have not said precisely what the algorithm should optimise: is $100$ after three steps better than $40$ after two steps? The next video defines the return, which answers that.

## Try it yourself

1. Starting from state 5, write down the sequence of states and rewards if the rover always goes left. How many steps until the day ends?
2. In state 4 the rover goes right. What reward does it receive on that step, and what is the next state $s'$? Which state does that reward belong to?

## Links

- Previous: [[01 - What is Reinforcement Learning]]
- Next: [[03 - The Return in reinforcement learning]]
