# Week 03 - Reinforcement Learning
# (Course 3: Unsupervised Learning, Recommenders, Reinforcement Learning)
# The Mars rover from the videos (6 states, rewards 100/0/0/0/0/40,
# states 1 and 6 terminal): exact Q(s,a) by value iteration for
# gamma = 0.5, 0.9 and 0.3 (videos 2, 3, 6, 7, 8), then tabular
# Q-learning with an epsilon-greedy policy that learns the same
# Q values from experience alone (videos 12, 14).
# TensorFlow is not installed here, so the DQN/Keras version from
# video 12 is shown in the notes only; this is the tabular version.
# Run: ~/venvs/ml/bin/python week03_code.py
# Needs: pip install numpy

import numpy as np

# States 1..6 (index 0..5). Reward R(s) is received in state s;
# states 1 and 6 are terminal (episode ends there).
R = np.array([100.0, 0, 0, 0, 0, 40.0])
TERMINAL = {0, 5}
ACTIONS = ["left", "right"]


def step(s, a):
    """Deterministic rover: move left/right, clipped at the ends."""
    return max(0, s - 1) if a == 0 else min(5, s + 1)


def value_iteration(gamma):
    """Q(s,a) = R(s) + gamma * max_a' Q(s',a')  (Bellman, video 8).
    Terminal states: Q = R(s), no future."""
    Q = np.zeros((6, 2))
    for _ in range(10000):
        Q_new = Q.copy()
        for s in range(6):
            for a in range(2):
                if s in TERMINAL:
                    Q_new[s, a] = R[s]
                else:
                    Q_new[s, a] = R[s] + gamma * Q[step(s, a)].max()
        if np.abs(Q_new - Q).max() < 1e-12:
            Q = Q_new
            break
        Q = Q_new
    return Q


for gamma in (0.5, 0.9, 0.3):
    Q = value_iteration(gamma)
    print(f"--- gamma = {gamma} ---")
    print("state   Q(s,left)  Q(s,right)   best action")
    for s in range(6):
        best = "-" if s in TERMINAL else ACTIONS[int(np.argmax(Q[s]))]
        print(f"  {s+1}     {Q[s,0]:9.2f}  {Q[s,1]:10.2f}   {best}")
    print()

# Video 3 check: gamma=0.5, always go left from state 4:
# return = 0 + 0.5*0 + 0.5^2*0 + 0.5^3*100 = 12.5
Q05 = value_iteration(0.5)
print(f"Check video 3: Q(state 4, left) at gamma=0.5 = {Q05[3,0]:.2f} "
      f"(video: 12.5)")
Q09 = value_iteration(0.9)
print(f"Check video 7: Q(state 5, left) at gamma=0.9 = {Q09[4,0]:.2f} "
      f"vs Q(state 5, right) = {Q09[4,1]:.2f} (video: 65.61 vs 36)")
print()

# ---------- Q-learning with epsilon-greedy (videos 12, 14) ----------
# Same rover, gamma = 0.5, but now Q is learned from experience:
# Q(s,a) <- Q(s,a) + alpha * (y - Q(s,a)),  y = R(s) + gamma*max_a' Q(s',a')
# (y = R(s) at a terminal state). Epsilon decays 1.0 -> 0.05.
rng = np.random.default_rng(3)
gamma, alpha = 0.5, 0.1
Q = np.zeros((6, 2))
episodes = 20000
for ep in range(episodes):
    epsilon = max(0.05, 1.0 - ep / (episodes * 0.8))  # decay, video 14
    s = int(rng.integers(1, 5))          # start in a non-terminal state
    while s not in TERMINAL:
        if rng.random() < epsilon:       # explore
            a = int(rng.integers(0, 2))
        else:                            # exploit (greedy)
            a = int(np.argmax(Q[s]))
        s_next = step(s, a)
        y = R[s] + gamma * Q[s_next].max()  # Q(terminal) = R(terminal)
        # note: reward belongs to current state s (video 2 convention)
        Q[s, a] += alpha * (y - Q[s, a])
        s = s_next
        if s in TERMINAL:
            Q[s, :] = R[s]               # terminal Q = its reward
print("Q-learning (epsilon-greedy, 20000 episodes, gamma=0.5):")
print("state   Q(s,left)  Q(s,right)   best action")
for s in range(6):
    best = "-" if s in TERMINAL else ACTIONS[int(np.argmax(Q[s]))]
    print(f"  {s+1}     {Q[s,0]:9.2f}  {Q[s,1]:10.2f}   {best}")
print(f"max |Q_learned - Q_exact| (non-terminal) = "
      f"{np.abs(Q[1:5] - Q05[1:5]).max():.3f}")
