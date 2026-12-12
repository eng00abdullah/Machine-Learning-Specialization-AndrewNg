# Review of key concepts

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 5 of 18 (6 min) — Arabic version: [[05 - Review of key concepts - عربي]]

This video reviews the concepts built up so far with the Mars rover, and shows that the same set of ideas describes very different applications.

## The concepts so far

The pieces of the formalism are:

- **States** — where the system can be.
- **Actions** — what it can choose to do.
- **Rewards** — the signal saying how well it is doing.
- **Discount factor** $\gamma$ — how much future rewards are worth compared to immediate ones.
- **Return** — the discounted sum of rewards, $R_1 + \gamma R_2 + \gamma^2 R_3 + \cdots$, used to score a behaviour.
- **Policy** $\pi(s)$ — the rule that picks an action in each state, chosen to maximise the return.

For the Mars rover: six states numbered 1 to 6, actions go left or go right, rewards $100$ in state 1, $40$ in state 6 and $0$ in between, and we used a discount factor of $0.5$ to keep the arithmetic simple.

## The same formalism for the helicopter

Now apply the same template to the autonomous helicopter from the first video. The **state** is the set of possible positions, orientations and speeds of the helicopter. The **actions** are the possible ways to move the control sticks. The **reward** might be $+1$ when it is flying well and $-1000$ if it crashes. The **discount factor** would be a number slightly less than one, say $0.99$, and the return is computed with exactly the same formula as for the rover. The job of the algorithm is to find a policy $\pi(s)$ that, given the helicopter's position $s$, says how to move the sticks.

## The same formalism for chess

Or take learning to play chess. The **state** is the position of all the pieces on the board. (Strictly, a bit more information than just the piece positions matters in chess, but we simplify.) The **actions** are the legal moves. A common **reward** choice is $+1$ for winning a game, $-1$ for losing and $0$ for a draw. The **discount factor** is usually very close to one, maybe $0.99$, $0.995$ or $0.999$, because a win many moves away is still almost as good as a win now. The return uses the same formula again, and the goal is a policy that, given a board position, picks a good move.

Notice how different these problems look on the surface — six positions on Mars, a flying helicopter, a chess board — yet they are all described by the same six ingredients. That is what makes the formalism useful: an algorithm developed for it can in principle be applied to all of them.

## Markov decision processes

This formalism has a name: a **Markov decision process**, or **MDP** for short. If you see that term in books or papers, it just means the setup from the last few videos.

The word "Markov" refers to a specific property: the future depends only on the current state, not on anything that happened before reaching it. In other words, what matters is where you are now, not how you got there. For the rover, being in state 4 is all that matters for what happens next, regardless of the path it took to arrive. For chess, the current board position is what matters, not the sequence of moves that produced it.

Another way to picture an MDP is as a loop between an agent and its environment. We control an agent — a robot, say — and choose actions $a$ using a policy $\pi$. The world responds: our position changes, or we sample a rock and carry out the science mission. We then observe the new state we are in and the reward we received, and the loop repeats. Many textbooks draw a diagram of exactly this agent–environment loop.

## What comes next

We now know how a reinforcement learning problem is set up. The next step is an algorithm for picking good actions, and the first ingredient is a quantity called the **state-action value function**. It turns out to be one of the key things a reinforcement learning algorithm computes, and the next video defines it.

## Try it yourself

1. Fill in the MDP template for a robot vacuum cleaner: what are the states, actions, rewards, a sensible discount factor, and what would the policy do?
2. What does the "Markov" part of Markov decision process mean? Give an example from the Mars rover where how the rover arrived at a state does not matter.

## Links

- Previous: [[04 - Making decisions Policies in reinforcement learning]]
- Next: [[06 - State-action value function definition]]
