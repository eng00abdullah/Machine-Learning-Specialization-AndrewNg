# What is Reinforcement Learning

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 1 of 18 (10 min) — Arabic version: [[01 - What is Reinforcement Learning - عربي]]

This is the last week of the specialization, and it is about reinforcement learning. It is not used in commercial products nearly as much as supervised learning yet, but it is one of the main pillars of machine learning and there is a lot of active research improving it. The basic idea is different from what we have done so far: instead of giving the algorithm the correct answer for every input, we only tell it when it is doing well and when it is doing poorly, and it has to figure out good behaviour by itself.

## The autonomous helicopter

The running example at the start is a Stanford autonomous helicopter. It weighs 32 pounds and carries an onboard computer, GPS, accelerometers, gyroscopes and a magnetic compass, so it can measure where it is quite accurately. A radio-controlled helicopter is flown with two control sticks. So imagine a program that, ten times per second, is told the helicopter's position, orientation and speed, and has to decide how to move the two sticks to keep it balanced in the air. That is genuinely hard — a normal radio-controlled helicopter is much harder to keep balanced than a quadcopter drone.

With reinforcement learning, this helicopter actually learned to fly stunts, including flying upside down. Nobody programmed the stick movements for that. The algorithm was told what counted as good flying, and it worked out the control itself.

## State and action

In reinforcement learning language, the position, orientation, speed and so on of the helicopter is called the **state**, usually written $s$. What the program outputs — how far to push the two control sticks — is called an **action**, written $a$. So the task is to find a mapping from state to action:

$$s \;\longrightarrow\; a$$

that keeps the helicopter flying well and not crashing. Later in the week this mapping gets a name: the policy.

## Why not just use supervised learning?

You could try to treat this as supervised learning: collect many states $x$ and have an expert pilot label each one with the best action $y$, then train a neural network to predict $y$ from $x$. The problem is that the label is very ambiguous. When the helicopter is moving through the air, is the right move to tilt a little to the left, or a lot? Increase the thrust slightly, or much more? There is no single clearly correct action to write down, so building a labelled dataset of ideal actions is very difficult. This comes up in a lot of robot control problems, and it is exactly where reinforcement learning fits better.

## The reward function

The key input we give instead is a **reward function**. It tells the system when it is doing well and when it is doing poorly. A useful analogy is training a puppy: you cannot really demonstrate the behaviour you want, so you let it act, say "good dog" when it does something right and "bad dog" when it does something wrong, and over time it learns to do more of the good things and fewer of the bad ones. Reinforcement learning works the same way — "good helicopter" when it flies well, "bad helicopter" when it crashes — and the algorithm's job is to find behaviour that gets more of the good outcomes.

Concretely, for the helicopter you might give a reward of $+1$ for every second it flies well, a negative reward when it flies poorly, and a large negative reward like $-1000$ if it crashes. That setup pushes it to spend as much time as possible flying well and to avoid crashing.

The loop below shows how this interaction works: the agent observes a state, picks an action, and the environment responds with a reward and a new state, over and over.

![](../Charts/chart-rl-loop.png)

Another demo makes the same point with a robot dog learning to get over obstacles. It was rewarded for making progress towards a goal, and it figured out by itself where to place its feet and how to climb over different obstacles. Programming those leg movements by hand would be extremely hard to even describe, but with only a reward signal the robot discovered them on its own.

## What to tell it, not how

This is the part that makes reinforcement learning powerful: you specify **what** you want, through the reward function, rather than **how** to achieve it, action by action. That gives a lot more flexibility in how the system can solve the problem, and it can find solutions you would not have thought of.

## Where it is used

Some applications mentioned in the video:

- **Controlling robots** — like the helicopter and the robot dog. In this week's practice lab we will implement reinforcement learning ourselves to land a lunar lander in simulation.
- **Factory optimization** — arranging things in a factory to maximise throughput and efficiency.
- **Financial trading** — for example, if you need to sell a million shares over several days, dumping them all at once would move the price against you. Reinforcement learning can help decide how to spread the trades over time to get a better price.
- **Games** — checkers, chess, bridge, Go, and many video games.

So the summary of this video: reinforcement learning does not need the right output $y$ for every input. You define a reward function that says when the system is doing well or poorly, and the algorithm figures out how to choose good actions. Next we formalise the problem with a much simpler example, a Mars rover.

## Try it yourself

1. For the helicopter, why is it hard to build a supervised learning dataset of states and ideal actions? What do we provide instead?
2. Suppose you want a robot arm to pick up boxes without dropping them. Sketch a reward function: what would you reward, and what would you punish heavily?

## Links

- Next: [[02 - Mars rover example]]
