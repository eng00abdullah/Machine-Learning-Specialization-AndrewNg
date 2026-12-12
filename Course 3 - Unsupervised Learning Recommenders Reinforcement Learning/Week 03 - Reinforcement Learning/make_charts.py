# Generates the charts/diagrams shown in the Week 03 videos
# (Course 3: Unsupervised Learning, Recommenders, Reinforcement Learning
#  — Reinforcement Learning).
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

plt.rcParams["figure.dpi"] = 150
os.makedirs("Charts", exist_ok=True)

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#2f855a"
RED = "#c53030"
GREY = "#4a5568"
PURPLE = "#6b46c1"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"Charts/{name}", bbox_inches="tight")
    plt.close(fig)
    print(name)


def box(ax, xy, w, h, text, fc, tc="white", fs=11):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec="none"))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, weight="bold")


def arrow(ax, p1, p2, text="", color=GREY, rad=0.0, fs=10, ty=0.03):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=1.8,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + ty, text,
                ha="center", fontsize=fs, color=color)


# 1. Agent-environment loop (video 1)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
box(ax, (0.5, 2), 2.6, 1.4, "Agent\n(policy $\\pi$)", BLUE)
box(ax, (6.9, 2), 2.6, 1.4, "Environment", ORANGE)
arrow(ax, (3.1, 3.1), (6.9, 3.1), "action $a$", rad=-0.25, ty=0.35)
arrow(ax, (6.9, 2.3), (3.1, 2.3), "state $s'$, reward $R(s)$", rad=-0.25, ty=-0.45)
ax.set_title("Reinforcement learning: act, observe state and reward, repeat")
save(fig, "chart-rl-loop.png")

# 2. Mars rover 6 states (video 2)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.axis("off")
rewards = [100, 0, 0, 0, 0, 40]
for i, r in enumerate(rewards):
    c = GREEN if i == 0 else (ORANGE if i == 5 else BLUE)
    ax.add_patch(Circle((1 + 2 * i, 2), 0.8, fc=c, ec="none"))
    ax.text(1 + 2 * i, 2.15, f"{i+1}", ha="center", va="center",
            color="white", fontsize=14, weight="bold")
    ax.text(1 + 2 * i, 1.62, f"R={r}", ha="center", va="center",
            color="white", fontsize=9)
    if i < 5:
        arrow(ax, (1.85 + 2 * i, 2.35), (2.15 + 2 * i, 2.35))
        arrow(ax, (2.15 + 2 * i, 1.65), (1.85 + 2 * i, 1.65))
ax.text(1, 3.3, "terminal", ha="center", color=GREEN, fontsize=10)
ax.text(11, 3.3, "terminal", ha="center", color=ORANGE, fontsize=10)
ax.set_title("Mars rover: 6 states, actions left/right, rewards 100 / 0 / 0 / 0 / 0 / 40")
save(fig, "chart-mars-rover.png")

# 3. Discount factor effect (video 3): return from state 4 going left
fig, ax = plt.subplots(figsize=(7, 4))
steps = np.arange(4)
for gamma, c in [(0.5, RED), (0.9, BLUE), (0.99, GREEN)]:
    vals = [0, 0, 0, gamma ** 3 * 100]
    ax.plot(steps, [gamma ** t * 100 for t in steps], "o--", color=c,
            label=f"weight on reward $t$ steps later, $\\gamma$={gamma}")
    ax.annotate(f"return from state 4 = {gamma**3*100:.1f}",
                (3, gamma ** 3 * 100), textcoords="offset points",
                xytext=(-150, 8), color=c, fontsize=10)
ax.set_xlabel("steps into the future $t$")
ax.set_ylabel("credit for a reward of 100")
ax.set_title("Discount factor: later rewards count less ($\\gamma^t R$)")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
save(fig, "chart-discount-return.png")

# 4. Q table heatmap gamma=0.5 (video 7)
Q = np.array([[100, 100], [50, 12.5], [25, 6.25], [12.5, 10], [6.25, 20],
              [40, 40]], dtype=float)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(Q, cmap="YlGnBu")
ax.set_xticks([0, 1]); ax.set_xticklabels(["left", "right"])
ax.set_yticks(range(6)); ax.set_yticklabels([f"state {i+1}" for i in range(6)])
for i in range(6):
    for j in range(2):
        ax.text(j, i, f"{Q[i,j]:g}", ha="center", va="center",
                fontsize=12, weight="bold" if Q[i, j] == Q[i].max() else "normal")
ax.set_title("Q(s, a) for the Mars rover, $\\gamma$ = 0.5\n(bold = best action)")
fig.colorbar(im, shrink=0.85)
save(fig, "chart-q-table.png")

# 5. Bellman backup (video 8)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
box(ax, (0.3, 2), 2.4, 1.3, "state $s$\naction $a$", BLUE)
box(ax, (7.3, 3.2), 2.4, 1.2, "state $s'$\nbest $a'$", GREEN)
box(ax, (7.3, 0.7), 2.4, 1.2, "other $a'$\n(not chosen)", GREY)
arrow(ax, (2.7, 3.0), (7.3, 3.9), "reward $R(s)$ now", rad=0.15, ty=0.3)
arrow(ax, (2.7, 2.3), (7.3, 1.3), "", rad=-0.1)
ax.text(5, 0.35, "$Q(s,a) = R(s) + \\gamma \\max_{a'} Q(s',a')$"
        "   (terminal: $Q = R(s)$)", ha="center", fontsize=12)
ax.set_title("Bellman equation: value now = reward now + discounted best future")
save(fig, "chart-bellman-backup.png")

# 6. Stochastic environment (video 9): intended vs actual moves
fig, ax = plt.subplots(figsize=(7, 4))
labels = ["moves left\n(as intended)", "slips right\n(random)"]
probs = [0.9, 0.1]
ax.bar(labels, probs, color=[GREEN, RED], width=0.5)
for i, p in enumerate(probs):
    ax.text(i, p + 0.02, f"{p:.0%}", ha="center", fontsize=13, weight="bold")
ax.set_ylim(0, 1.05); ax.set_ylabel("probability")
ax.set_title("Stochastic environment: action 'left' does not always go left\n"
             "return = expected (average) return over randomness")
ax.grid(axis="y", alpha=0.3)
save(fig, "chart-stochastic.png")

# 7. Continuous state space (video 10): state vector examples
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
box(ax, (0.3, 3.4), 4.2, 1.2, "Helicopter: position, velocity,\nangles, angular velocities...", BLUE, fs=10)
box(ax, (5.5, 3.4), 4.2, 1.2, "Factory: temperatures,\npressures, machine settings...", ORANGE, fs=10)
box(ax, (0.3, 1.2), 4.2, 1.2, "Self-driving car: positions and\nspeeds of nearby cars...", PURPLE, fs=10)
box(ax, (5.5, 1.2), 4.2, 1.2, "Lunar lander: $x, y, \\dot{x}, \\dot{y}$,\nangle, angular vel., leg contacts", GREEN, fs=10)
ax.set_title("Continuous state spaces: state s is a vector of real numbers")
save(fig, "chart-continuous-state.png")

# 8. Lunar lander (video 11)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.set_xlim(-5, 5); ax.set_ylim(0, 6); ax.axis("off")
ax.plot([-5, 5], [0.4, 0.4], color=GREY, lw=3)
ax.plot([-1, 1], [0.45, 0.45], color=GREEN, lw=6)
ax.text(0, 0.05, "landing pad: +100 to +140", ha="center", color=GREEN)
# lander body + legs + flame
ax.add_patch(FancyBboxPatch((-0.7, 3.6), 1.4, 0.9,
                            boxstyle="round,pad=0.05", fc=BLUE, ec="none"))
ax.plot([-0.6, -1.1], [3.6, 2.7], color=BLUE, lw=3)
ax.plot([0.6, 1.1], [3.6, 2.7], color=BLUE, lw=3)
ax.plot([0, -0.35, 0.35, 0], [3.6, 2.5, 2.5, 3.6], color=ORANGE, lw=2)
ax.text(2.6, 4.2, "state: $x, y, \\dot{x}, \\dot{y}, \\theta, \\dot{\\theta}$,\nleg contacts (8 numbers)",
        fontsize=10, color=GREY)
ax.text(2.6, 3.0, "actions: nothing / left /\nmain / right engine", fontsize=10, color=GREY)
ax.text(-4.8, 5.4, "crash: -100    soft landing: +100    "
        "moving toward pad: +, away: -", fontsize=11, color=RED)
ax.set_title("Lunar lander (gamma = 0.98 in the video)")
save(fig, "chart-lunar-lander.png")

# 9. DQN training loop (video 12)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.5); ax.axis("off")
box(ax, (0.3, 3.6), 2.8, 1.2, "1. Take actions\n(epsilon-greedy)", BLUE, fs=10)
box(ax, (3.6, 3.6), 2.8, 1.2, "2. Store tuples\n(s, a, R(s), s')", ORANGE, fs=10)
box(ax, (6.9, 3.6), 2.8, 1.2, "3. Sample training\nexamples, compute y", PURPLE, fs=10)
box(ax, (3.6, 0.9), 2.8, 1.2, "4. Train Q-network\non (x, y) by MSE", GREEN, fs=10)
arrow(ax, (3.1, 4.2), (3.6, 4.2))
arrow(ax, (6.4, 4.2), (6.9, 4.2))
arrow(ax, (8.3, 3.6), (6.0, 2.1), rad=0.2)
arrow(ax, (3.6, 1.5), (1.7, 3.6), "repeat", rad=0.2, ty=0)
ax.text(5, 0.3, "$y = R(s) + \\gamma \\max_{a'} Q(s',a')$"
        "   (terminal: $y = R(s)$)", ha="center", fontsize=12)
ax.set_title("Deep Q-learning (DQN) training loop")
save(fig, "chart-dqn-loop.png")

# 10. Epsilon-greedy (video 14): epsilon decay
fig, ax = plt.subplots(figsize=(7, 4))
steps = np.linspace(0, 100, 200)
eps = np.maximum(0.05, 1.0 - steps / 80)
ax.plot(steps, eps, color=PURPLE, lw=2.5)
ax.axhline(0.05, color=GREY, ls="--")
ax.annotate("start: epsilon = 1.0\n(all random, explore)",
            (2, 0.97), fontsize=10, color=PURPLE)
ax.annotate("later: epsilon = 0.05\n(95% greedy, 5% random)",
            (58, 0.16), fontsize=10, color=PURPLE)
ax.set_xlabel("training progress (%)"); ax.set_ylabel("epsilon")
ax.set_title("Epsilon-greedy: explore early, exploit later")
ax.grid(alpha=0.3)
save(fig, "chart-epsilon-greedy.png")

# 11. Soft updates (video 15): target weights trailing online weights
fig, ax = plt.subplots(figsize=(7, 4))
t = np.arange(60)
online = 1 - np.exp(-t / 12) + 0.05 * np.sin(t / 3)
target = np.zeros_like(online)
tau = 0.05
for i in range(1, len(t)):
    target[i] = tau * online[i] + (1 - tau) * target[i - 1]
ax.plot(t, online, color=BLUE, lw=2, label="online network weights W")
ax.plot(t, target, color=ORANGE, lw=2.5,
        label="target network weights W- (soft update)")
ax.set_xlabel("training steps"); ax.set_ylabel("a weight value (illustrative)")
ax.set_title("Soft updates: $W^- \\leftarrow \\tau W + (1-\\tau) W^-$, "
             "$\\tau$ small (e.g. 0.01)")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
save(fig, "chart-soft-updates.png")

print("done")
