# The Return in reinforcement learning

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 3 of 18 (11 min) — Arabic version: [[03 - The Return in reinforcement learning - عربي]]

In the Mars rover example, different behaviours lead to different sequences of rewards. But how do we say whether one sequence is better than another? Is $100$ a few steps away better than $40$ closer by? The **return** is the quantity that captures this comparison.

A simple analogy: there is a five-dollar bill at your feet that you can pick up right now, and a ten-dollar bill half an hour's walk across town. Ten dollars is more money, but the walk might make the five dollars more attractive. The return captures the idea that rewards you can get sooner are worth more than rewards that take a long time to reach.

## Defining the return

Take the rover starting in state 4 and going left. The rewards are $0$ in state 4, $0$ in state 3, $0$ in state 2, and $100$ in the terminal state 1. The return is the sum of these rewards, but with each later reward weighted down by a **discount factor**, written with the Greek letter gamma, $\gamma$. If we pick $\gamma = 0.9$, the return is:

$$0 + 0.9 \times 0 + 0.9^2 \times 0 + 0.9^3 \times 100 = 0.729 \times 100 = 72.9$$

In general, if the rewards over time are $R_1, R_2, R_3, R_4, \dots$ until the terminal state, the return is:

$$\text{Return} = R_1 + \gamma R_2 + \gamma^2 R_3 + \gamma^3 R_4 + \cdots$$

The first reward counts in full. The second is multiplied by $\gamma$, the third by $\gamma^2$, and so on, so rewards further in the future count for less and less. This makes the algorithm a little bit **impatient**: getting a reward sooner gives a higher return than getting the same reward later.

The chart below shows how the weight on a reward shrinks as it moves further into the future, for different values of $\gamma$.

![](../Charts/chart-discount-return.png)

## Choosing the discount factor

In real applications $\gamma$ is usually close to 1, like $0.9$, $0.99$ or even $0.999$, so future rewards still matter a lot. For the Mars rover example, though, the video uses $\gamma = 0.5$ to make the numbers easy to follow. That discounts the future very heavily: each extra step of waiting halves the credit a reward gets. With $\gamma = 0.5$, going left from state 4 gives:

$$0 + 0.5 \times 0 + 0.5^2 \times 0 + 0.5^3 \times 100 = 12.5$$

In finance, the discount factor has a natural meaning: the time value of money. A dollar today is worth a bit more than a dollar in the future, because today's dollar can be put in the bank and earn interest. So $\gamma$ represents how much less a future dollar is worth compared to one today.

## Returns depend on the actions

The return depends on the rewards, and the rewards depend on the actions taken, so the return depends on the behaviour. Let us compute returns for a few behaviours with $\gamma = 0.5$.

**Always go left.** Starting from state 4 the return is $12.5$, as above. Starting from state 3 it is $25$, because the $100$ is reached one step sooner and discounted less. From state 2 it is $50$, and from state 1 itself it is $100$, since the reward arrives immediately with no discounting. From state 5, going left all the way takes four steps to reach state 1, so the return is $0.5^4 \times 100 = 6.25$. From the terminal state 6, the return is just its reward, $40$.

**Always go right.** From state 4 the rewards are $0$, $0$, $40$, so the return is $0 + 0.5 \times 0 + 0.5^2 \times 40 = 10$. Working through the other states the same way: from state 5 the return is $20$, from state 3 it is $5$, from state 2 it is $2.5$, from state 1 it is $100$ and from state 6 it is $40$. For most states this is worse than always going left, which suggests always going right is not such a good idea.

**Mixing actions.** We do not have to always go one way. Consider going left from states 2, 3 and 4, but right from state 5, since state 5 is so close to the $40$ reward. The returns from states 1 to 6 are then $100$, $50$, $25$, $12.5$, $20$ and $40$. For example, starting in state 5 and going right gives rewards $0$ then $40$, so the return is $0 + 0.5 \times 40 = 20$. This mixed behaviour gets the best of both: the big reward from the left side, and the nearby reward when starting close to it.

## Negative rewards

So far all rewards were zero or positive. If some rewards are negative, discounting has an interesting effect: it encourages the system to push negative rewards as far into the future as possible. Think of owing someone \$10, a reward of $-10$. If you can postpone paying for a few years, you are better off, because \$10 paid years from now is worth less than \$10 paid today. For financial problems, and many others, that is actually the right behaviour for the system to have.

So the return is the discounted sum of rewards, with distant rewards weighted by higher powers of $\gamma$. Now that we can score a behaviour with a single number, the next video formalises the goal: find the way of choosing actions that maximises the return.

## Try it yourself

1. With $\gamma = 0.5$, compute the return of starting in state 3 and always going right. Then compare it with always going left from state 3.
2. A system gets rewards $R_1 = 10$, $R_2 = 10$, $R_3 = 10$ and then terminates. What is the return if $\gamma = 0.9$? What if $\gamma = 0.5$? Which value of $\gamma$ makes the system more patient?

## Links

- Previous: [[02 - Mars rover example]]
- Next: [[04 - Making decisions Policies in reinforcement learning]]
