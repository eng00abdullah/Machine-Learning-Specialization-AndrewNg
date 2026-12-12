# Practice Questions - Week 03

Answer each question first, then open the folded answer to check yourself.

## 1. What makes reinforcement learning different from supervised learning, in terms of what data you get?

> [!note]- Answer
> In supervised learning you get labeled examples with the correct output. In RL you only get rewards (positive or negative) after taking actions, and the reward may come many steps after the actions that caused it. The algorithm must discover by trial and error which actions lead to high total reward — nobody tells it the right action in each state.

## 2. In the Mars rover example, what are the states, actions, rewards, and terminal states? Which state does a reward belong to?

> [!note]- Answer
> Six states in a line; actions are move left and move right. Rewards are R = [100, 0, 0, 0, 0, 40] for states 1 to 6. States 1 and 6 are terminal: reaching one ends the episode. The reward R(s) belongs to the state you are currently in, not the one you move to.

## 3. Write the return formula and compute the return from state 4 going left every time with gamma = 0.5, and going right every time. Which is better?

> [!note]- Answer
> Return G = R_1 + gamma R_2 + gamma^2 R_3 + ... Going left: 0 + 0.5(0) + 0.5^2(0) + 0.5^3(100) = 12.5. Going right: 0 + 0.5(0) + 0.5^2(40) = 10. Left is better, even though the 100 reward is one step farther away than the 40.

## 4. What does the discount factor gamma do, what values are typical, and how does it affect negative rewards?

> [!note]- Answer
> Gamma (a little less than 1, typically 0.9, 0.99 or 0.999) discounts future rewards: a reward t steps away counts gamma^t times as much. It makes the algorithm impatient, preferring sooner rewards. With negative rewards it does the opposite of what you might expect: it incentivizes pushing the negative reward as far into the future as possible, like preferring to pay $10 later rather than today.

## 5. What is a policy, and what is the goal of RL in terms of policies?

> [!note]- Answer
> A policy pi maps each state to an action, pi(s) = a. The goal is to find a policy that maximizes the return (the discounted sum of rewards) — ideally the optimal policy, which picks the best action in every state.

## 6. Define Q(s, a) precisely. If you know Q for all state-action pairs, how do you act?

> [!note]- Answer
> Q(s, a) is the return you get if you start in state s, take action a once, and then behave optimally from then on. With Q known, acting optimally is trivial: in each state pick a = argmax_a Q(s, a).

## 7. With gamma = 0.9, Q(state 5, left) = 65.61 and Q(state 5, right) = 36. Explain where 36 comes from and why left wins here but not at gamma = 0.5.

> [!note]- Answer
> Going right from state 5 lands in terminal state 6 with reward 40 one step later, so Q = 0 + 0.9 x 40 = 36. Going left heads for the 100, discounted over more steps: 0.9^4 x 100 = 65.61. At gamma = 0.5 the far reward is discounted much harder (Q left = 6.25 vs Q right = 20), so the nearer 40 wins. Larger gamma = more patient.

## 8. State the Bellman equation, define every symbol, and give the terminal-state case.

> [!note]- Answer
> Q(s, a) = R(s) + gamma max_a' Q(s', a'), where s is the current state, a the action taken, R(s) the reward in s, gamma the discount factor, s' the state you land in, and a' ranges over actions available in s'. If s is terminal, Q(s, a) = R(s) — there is no future return.

## 9. (Optional) In a stochastic environment, action "left" only moves left 90% of the time. What changes in how return and Q are defined?

> [!note]- Answer
> The same policy can now produce different trajectories and different returns, so return and Q(s, a) are defined as the expected (average) return over the randomness. The Bellman equation averages max_a' Q(s', a') over the possible next states s', weighted by their probabilities.

## 10. Why can't you use a Q table for the lunar lander, and what replaces it? Give the lander's state and actions.

> [!note]- Answer
> Its state is continuous — 8 real numbers (x, y, x-velocity, y-velocity, angle, angular velocity, two leg-contact indicators) — so there are infinitely many states and no table can cover them. A neural network Q(s, a; W), a Deep Q-Network, approximates Q instead. Actions: do nothing, fire left, main, or right engine.

## 11. Describe the DQN training loop: what tuples are stored, and how is each training target y computed?

> [!note]- Answer
> Repeat: take actions in the environment, store tuples (s, a, R(s), s'); sample tuples and build supervised examples with input x = (s, a) and target y = R(s) + gamma max_a' Q(s', a'), or y = R(s) if s' is terminal (more precisely if the episode ended). Then train the network on (x, y) with mean squared error. The target uses the network's own predictions, updated as training proceeds.

## 12. What is the improved neural network architecture for Q, and why is it better than inputting (s, a)?

> [!note]- Answer
> Input only the state s and have the network output Q values for all actions at once (one output unit per action). It is better because a single forward pass gives you Q for every action, so picking argmax_a Q(s, a) and computing max_a' Q(s', a') for targets is much faster than running the network once per action.

## 13. Explain the epsilon-greedy policy, typical epsilon values, and why pure greediness fails.

> [!note]- Answer
> With probability 1 - epsilon take the greedy action argmax_a Q(s, a) (exploit what you know); with probability epsilon take a random action (explore). Epsilon is often 0.05, or starts at 1.0 and decays during training. Pure greediness (epsilon = 0) can lock onto a mediocre action forever: if early estimates underrate the truly best action, it is never tried again, so its estimate never improves.

## 14. (Optional) What are mini-batches and soft updates, and what problem does each solve?

> [!note]- Answer
> Mini-batch training updates the network on small random batches of stored tuples instead of one example at a time: it is faster through vectorization and the updates are less correlated. Soft updates keep a separate target network W- for computing y and move it slowly toward the online weights, W- <- tau W + (1 - tau) W- with small tau (e.g. 0.01), so the target does not jump around chasing the network's own changing predictions, which stabilizes training.
