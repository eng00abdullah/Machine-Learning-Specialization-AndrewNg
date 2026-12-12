# State-action value function example

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 7 of 18 (6 min) — Arabic version: [[07 - State-action value function example - عربي]]

## Playing with the Mars rover numbers

The last video defined $Q(s,a)$: the return you get if you start in state $s$, take action $a$ once, and then behave optimally after that. This short video is about building intuition for those numbers by changing the problem and watching $Q(s,a)$ and the optimal policy change with it. There is an optional lab notebook for this, and the point is to experiment yourself rather than just look at one fixed table.

The notebook sets up the familiar Mars rover: six states, two actions (left and right), a reward of 100 at the left terminal state, 40 at the right terminal state, and 0 in the intermediate states. The discount factor starts at $\gamma = 0.5$. There is also a misstep probability parameter, which is ignored for now and comes back in a later video. Running the helper code computes the optimal policy and the $Q$ values for every state-action pair. How that computation is done is not the focus yet; a learning algorithm for estimating $Q(s,a)$ comes later.

The chart below shows the $Q(s,a)$ values for the Mars rover states in the original setup.

![](../Charts/chart-q-table.png)

## Shrinking the right-hand reward

First change: keep everything else the same but drop the right terminal reward from 40 to only 10. Now look at state 5, which is right next to that terminal state. Going left from state 5 and then behaving optimally gives a return of 6.25, while going right gives only 5. So even though the rover is very close to the right-hand reward, it is still better to turn around and head all the way left toward the 100. In fact, with the right reward that small, the optimal policy is to go left from every state.

## Changing the discount factor

Next, put the right reward back to 40 and change $\gamma$ instead. With $\gamma = 0.9$, future rewards are discounted much less: they get multiplied by powers of 0.9 rather than powers of 0.5. The rover becomes more patient and more willing to wait for the bigger reward. In state 5, going left now gives 65.61, compared with 36 for going right. That 36 makes sense on its own, since it is $0.9 \times 40$. But the patient rover still prefers the long trip left, even from state 5.

Now go the other way and set $\gamma = 0.3$. Future rewards shrink very fast, so the rover is extremely impatient. This time, in state 4 it no longer has the patience to go for the distant 100. It would rather take the smaller reward of 40, simply because that reward is closer and therefore discounted less.

## What to take from the lab

The suggestion is to open the optional lab and try your own combinations: change the terminal rewards, change $\gamma$, and watch three things move together — the $Q(s,a)$ values, the optimal return from each state (which is just the larger of the two $Q$ values in that state), and the optimal policy that those values imply. Seeing the policy flip when a reward shrinks or when $\gamma$ changes makes the definition of $Q(s,a)$ feel much more concrete.

After that, the next step is the equation that lets us compute these values in the first place: the Bellman equation, probably the single most important equation in reinforcement learning.

## Try it yourself

1. With the right terminal reward reduced to 10 and $\gamma = 0.5$, why does the rover in state 5 still prefer going left (6.25) over going right (5)?
2. If you increase $\gamma$ from 0.5 toward 0.9, what happens to the rover's willingness to travel far for the reward of 100, and why?

## Links

- Previous: [[06 - State-action value function definition]]
- Next: [[08 - Bellman Equation]]
