# Learning the state-value function

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 12 of 18 (17 min) — Arabic version: [[12 - Learning the state-value function - عربي]]

## A neural network for Q(s,a)

The key idea for controlling the lunar lander, and for many other reinforcement learning problems, is to train a neural network to compute, or approximate, the state-action value function $Q(s,a)$. Once you have good estimates of $Q(s,a)$, picking actions is easy, as before.

Concretely, the network takes the current state and a candidate action as input and outputs an estimate of $Q(s,a)$ for that pair. For the lunar lander, the state is the list of eight numbers from the last video: $x, y, \dot{x}, \dot{y}, \theta, \dot{\theta}, l, r$. The action is one of four — nothing, left, main, right — and it is encoded as a one-hot vector of four numbers. The first action might be $[1,0,0,0]$, the second $[0,1,0,0]$, and so on. Putting state and action together gives a list of $8 + 4 = 12$ numbers, which we call the input $x$ to the network.

Feed those 12 numbers into a network with, say, 64 units in the first hidden layer, 64 units in the second hidden layer, and a single output unit. That output is the network's estimate of $Q(s,a)$. Because we will train it with neural network methods, this output is also referred to as the target value $y$ that we want the network to approximate.

In code, using TensorFlow/Keras as in the video, that architecture looks like this (shown here as in the video; TensorFlow is not installed in this workspace, so this snippet is not run here):

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# input: 8 state numbers + 4 one-hot action numbers = 12
model = Sequential([
    Dense(64, activation="relu", input_shape=(12,)),
    Dense(64, activation="relu"),
    Dense(1),                     # output: estimate of Q(s, a)
])
model.compile(optimizer="adam", loss="mse")
```

If the trained network estimates $Q(s,a)$ accurately, then whenever the lander is in some state $s$ you can evaluate all four actions: $Q(s,\text{nothing})$, $Q(s,\text{left})$, $Q(s,\text{main})$ and $Q(s,\text{right})$. Whichever is largest tells you which action to take. If $Q(s,\text{main})$ is the biggest, fire the main engine.

## Bellman gives us training examples

So how do we train such a network? The plan is to use the Bellman equation to manufacture a training set of examples $(x, y)$, and then apply ordinary supervised learning, exactly as in the neural networks material from Course 2, to learn the mapping from $x$ to $y$.

Recall the Bellman equation:

$$Q(s,a) = R(s) + \gamma \max_{a'} Q(s', a')$$

The right-hand side is what $Q(s,a)$ should equal, so call that value $y$. The input $x$ is the state-action pair $(s,a)$. The network's job is to predict $y$ from $x$. In supervised learning language, we are training a function $f$ with parameters $w, b$ — the weights and biases of the layers — so that its output on input $x$ is close to the target $y$.

Where do the training examples come from? From trying things in the simulator. Even without a good policy, you can take actions in the lunar lander, sometimes random ones: fire the left thruster, the right thruster, the main engine, or do nothing. Each attempt tells you that you were in some state $s$, took some action $a$, received a reward $R(s)$, and ended up in a new state $s'$. Those four pieces form a tuple $(s, a, R(s), s')$. The action might have been good or terrible; either way, the tuple is useful experience.

Do this many times — say 10,000 times — and you collect tuples $(s_1, a_1, R(s_1), s'_1)$, $(s_2, a_2, R(s_2), s'_2)$, and so on up to the 10,000th. Each tuple is enough to create one training example. The first two elements give the input: $x_1$ is $s_1$ and $a_1$ put together, eight state numbers plus the four-number one-hot action. The last two elements give the target, using the right-hand side of Bellman:

$$y_1 = R(s_1) + \gamma \max_{a'} Q(s'_1, a')$$

The second tuple likewise gives $x_2$ from $(s_2, a_2)$ and $y_2 = R(s_2) + \gamma \max_{a'} Q(s'_2, a')$, and so on, until you have 10,000 examples with 12-feature inputs and numeric targets. Training then minimises a loss such as mean squared error between the network's prediction and $y$:

$$\text{loss} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x_i) - y_i \right)^2$$

One obvious worry: computing $y$ needs $Q(s',a')$, but $Q$ is the very thing we do not know yet. The answer is that $Q$ here is just our current guess, starting from a totally random one, and the algorithm improves that guess over time. The next section puts the whole loop together.

The chart below shows the full training loop: act, store tuples, build targets with Bellman, train, and repeat with a better $Q$.

![](../Charts/chart-dqn-loop.png)

## The full algorithm: DQN

Then repeat the following. Take actions in the lunar lander — at first largely random, sometimes good, sometimes bad, it does not matter — and store the resulting tuples $(s, a, R(s), s')$. You may take hundreds of thousands of steps in total, so to avoid using excessive memory, common practice is to keep only the 10,000 most recent tuples. That store of recent experience is called the replay buffer.

From time to time, train the network. Take the 10,000 stored tuples and build a training set: for each tuple, $x$ is the 12 numbers from $(s,a)$, and the target is

$$y = R(s) + \gamma \max_{a'} Q(s', a')$$

where $Q$ on the right is our current network — initially the randomly initialised one, so not a good guess, but a guess. Train a new network, call it $Q_{\text{new}}$, to approximate $y$ from $x$, using supervised learning with mean squared error. This $Q_{\text{new}}$ should be a slightly better estimate of the true state-action value function, so set $Q := Q_{\text{new}}$ and continue.

That replacement is the engine of the whole method. On the next round of training, the targets are computed with a better $Q$, so $Q(s',a')$ is a better estimate, which makes the new targets better, which makes the next network better still. Iterate this many times — act, store experience, build Bellman targets, train, update $Q$ — and the estimate gradually becomes a good approximation of the true $Q(s,a)$, good enough to pick good actions with. Many of these ideas are due to Mnih et al.

This algorithm is called DQN, for Deep Q Network, because it uses deep learning, a neural network, to learn the $Q$ function. As described here it will sort of work on the lunar lander: it may take a long time to converge and may not land perfectly. With a couple of refinements, covered in the next few videos, it can work much better.

## Try it yourself

1. A tuple is $(s, a, R(s), s')$. Which parts form the input $x$, which parts form the target $y$, and what is the formula for $y$?
2. At the very start, the network's guess for $Q$ is random, so the targets $y$ are poor. Why does the algorithm still improve over repeated rounds?

## Links

- Previous: [[11 - Lunar lander]]
- Next: [[13 - Algorithm refinement Improved neural network architecture]]
