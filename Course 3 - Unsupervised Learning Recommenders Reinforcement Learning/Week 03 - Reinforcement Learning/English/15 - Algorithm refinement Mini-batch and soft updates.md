# Algorithm refinement Mini-batch and soft updates

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 15 of 18 (11 min, optional) — Arabic version: [[15 - Algorithm refinement Mini-batch and soft updates - عربي]]

This optional video covers two last refinements. Mini-batches speed the algorithm up (and the idea is just as useful in supervised learning), while soft updates help it converge more reliably. The algorithm works without them, but with them it runs noticeably better.

## Mini-batches, first in supervised learning

To see the idea, go back to the housing price example from the first course. Linear regression there had a cost $J(w,b) = \frac{1}{2m}\sum (\hat{y} - y)^2$ over $m$ training examples, and gradient descent repeatedly updated $w$ and $b$ using the derivatives of that cost. Back then $m$ was tiny, about 47 examples.

Now imagine $m = 100$ million instead — a national census of housing units is that size. Every single gradient descent step would require averaging over all 100 million examples, then taking one tiny step, then scanning the whole dataset again for the next step. That is extremely slow.

Mini-batch gradient descent avoids using everything at once. Pick a smaller number, say $m' = 1{,}000$, and on each iteration compute the cost and gradient using only a subset of $m'$ examples:

$$J(w,b) \approx \frac{1}{2m'} \sum_{\text{mini-batch}} \left(\hat{y} - y\right)^2$$

Each iteration now looks at 1,000 examples instead of 100 million, so each step is far cheaper. You can scan through the data in chunks, or pick a fresh random subset each time.

Why is this reasonable? Even five housing examples are somewhat representative of the line you eventually want to fit, so a step that fits those five a bit better is a sensible step. The next iteration uses a different five, and so on. On the cost contours, batch gradient descent moves reliably toward the minimum at every step, whereas mini-batch steps head roughly the right way but noisily — occasionally an unlucky subset even sends you briefly in the wrong direction. On average, though, you drift toward the minimum, and because each iteration is so much cheaper, the overall algorithm is much faster. For large supervised datasets, mini-batch versions (often with optimizers like Adam) are the norm rather than full batch gradient descent.

## Mini-batches in the reinforcement learning algorithm

The same idea applies to the replay buffer. Even if you have stored the 10,000 most recent $(s, a, R(s), s')$ tuples, you do not have to train on all 10,000 every time. Instead, take a subset of, say, 1,000 tuples, build 1,000 training examples from them, and train the network on just those. Each round of training becomes a bit noisier but much faster, and overall the reinforcement learning algorithm speeds up.

## Soft updates

The second refinement concerns the step "set $Q = Q_{\text{new}}$" in the algorithm. That step copies the newly trained network over the old one in one abrupt jump. If the new network happens, by chance, to be a bit worse than the old one, you have just overwritten your $Q$ function with a worse, noisier version.

Write the old network's parameters as $W, B$ and the newly trained ones as $W_{\text{new}}, B_{\text{new}}$. The original step sets $W = W_{\text{new}}$ and $B = B_{\text{new}}$. A soft update instead moves only a small fraction of the way:

$$W := 0.01\,W_{\text{new}} + 0.99\,W, \qquad B := 0.01\,B_{\text{new}} + 0.99\,B$$

In general, with a small rate $\tau$ (here $\tau = 0.01$), the target parameters $W^-$ trail slowly behind the newly trained ones:

$$W^- := \tau\,W_{\text{new}} + (1-\tau)\,W^-$$

The two coefficients are hyperparameters and should add up to one; they control how aggressively you move toward the new values. At one extreme, $W := 1 \cdot W_{\text{new}} + 0 \cdot W$ is exactly the original hard copy. With a soft update you accept only a little of the new network each time, so one unlucky training round cannot suddenly wreck your estimate of $Q(s,a)$. In practice this makes training converge more reliably, with less oscillation or divergence.

The chart below illustrates both ideas: the target weights trailing slowly behind the online weights under soft updates, and training on small mini-batches drawn from a large replay buffer.

![](../Charts/chart-soft-updates.png)

With mini-batching and soft updates added, the lunar lander — a fairly complex, challenging application — can be made to work really well and land safely. Next, a short look at where reinforcement learning stands as a field today.

## Try it yourself

1. Your replay buffer holds 10,000 tuples and you train on mini-batches of 1,000. What do you gain and what do you give up compared with training on all 10,000 each time?
2. If $W = 2.0$ and $W_{\text{new}} = 3.0$, what is $W$ after one soft update with $\tau = 0.01$? What would it be after a hard update?

## Links

- Previous: [[14 - Algorithm refinement epsilon-greedy policy]]
- Next: [[16 - The state of reinforcement learning]]
