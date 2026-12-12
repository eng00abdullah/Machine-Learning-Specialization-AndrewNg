# TensorFlow implementation of collaborative filtering

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 6 of 15 (11 min) — Arabic version: [[06 - TensorFlow implementation of collaborative filtering - عربي]]

TensorFlow is mostly known as a neural network tool, but it is also very handy for other learning algorithms like collaborative filtering. The main reason is that for gradient descent you normally need the derivatives of the cost function, and TensorFlow can work those derivatives out for you automatically. You write down how to compute the cost $J$, and TensorFlow figures out the derivative terms needed to optimize it — no calculus by hand.

## A tiny example first

Recall the picture from Course 1 for optimizing $w$ in linear regression with $b = 0$, so the model is $f(x) = wx$ and gradient descent repeatedly does

$$w := w - \alpha \frac{\partial}{\partial w} J(w)$$

(and a similar update for $b$ if you are optimizing $b$ too). The hard part can be computing that derivative term. To see how TensorFlow helps, take a very simple cost, $J = (wx - 1)^2$: one training example with $y = 1$, prediction $wx$, and no $b$.

```python
w = tf.Variable(3.0)   # parameter to optimize, starts at 3.0
x = 1.0
y = 1.0
alpha = 0.01

for iter in range(30):
    with tf.GradientTape() as tape:
        f = w * x
        J = (f - y) ** 2
    dJdw = tape.gradient(J, w)
    w.assign_add(-alpha * dJdw)
```

Declaring `w` as a `tf.Variable` is how you tell TensorFlow that $w$ is a parameter you want to optimize. Inside the `with tf.GradientTape() as tape:` block you compute the prediction and the cost, and TensorFlow records the sequence of operations used to compute $J$. That recording is what makes automatic differentiation possible: afterwards `tape.gradient(J, w)` hands you $\frac{\partial J}{\partial w}$ without you deriving anything. Then you take the usual gradient step, subtracting $\alpha$ times the derivative. TensorFlow variables need slightly special handling, which is why the update uses `assign_add` instead of a plain assignment — in the practice lab all of this syntax is given to you, so you do not need to memorize it.

Starting at $w = 3$, TensorFlow finds the slope there, takes a step, recomputes the derivative, and so on, until $w$ settles at the optimum $w = 1$. This feature is called **autodiff** (automatic differentiation). You will also hear people say "autograd"; strictly that is the name of a specific software package for automatic differentiation, but people often use it to mean the same idea. PyTorch supports autodiff too.

## Collaborative filtering with autodiff

Once derivatives come for free, you are not limited to plain gradient descent — you can use a stronger optimizer such as Adam. The pattern for collaborative filtering looks like this:

```python
optimizer = tf.keras.optimizers.Adam(learning_rate=...)  # learning rate as specified

for iter in range(200):
    with tf.GradientTape() as tape:
        cost_value = cofi_cost_func(X, W, b, Ynorm, R, num_users, num_movies, lambda_)
    grads = tape.gradient(cost_value, [X, W, b])
    optimizer.apply_gradients(zip(grads, [X, W, b]))
```

The cost function here is the collaborative filtering cost from the earlier videos: it takes the item features $X$, the user parameters $W$ and $b$, the mean-normalized ratings `Ynorm`, the matrix $R$ marking which entries actually have a rating, the number of users $n_u$ (`num_users`), the number of movies $n_m$ (`num_movies`), and the regularization parameter $\lambda$. Your job is only to implement that cost correctly. The gradient tape records how the cost was computed, `tape.gradient` returns the derivatives with respect to $X$, $W$, and $b$ all at once, and the Adam optimizer applies the update. The `zip` in the last line just pairs each gradient with the variable it belongs to, in the order `apply_gradients` expects.

For comparison, plain gradient descent on this problem would update each of $W$, $b$, and $X$ separately using its own partial derivative, repeated until convergence. With autodiff plus Adam, TensorFlow handles all of that machinery for you.

As training runs, the cost should fall steadily over the iterations while $X$, $W$, and $b$ are all being tuned at the same time, which is what the chart below shows.

![](../Charts/chart-tf-collaborative.png)

The practice lab uses a real dataset — the MovieLens dataset (due to Harper and Konstan) of actual movies rated by actual people — so you get to see what the algorithm does on real ratings.

## Why not Dense layers and model.fit?

You might wonder why this is not done with the usual recipe of Dense layers, `model.compile`, and `model.fit`. The reason is that the collaborative filtering cost does not neatly fit into a Dense layer or the other standard neural network layer types. So instead you implement the cost function yourself and lean on TensorFlow's autodiff and its Adam optimizer to do the heavy lifting. If your model is a stack of standard layers, the compile/fit recipe is fine; when it is not, these lower-level tools still give you an effective way to implement the learning algorithm.

## Try it yourself

1. In the tiny example, $J = (wx - 1)^2$ with $x = 1$ and $w$ starting at 3. What is $\frac{\partial J}{\partial w}$ at the start, and does the first gradient step move $w$ up or down?
2. In the collaborative filtering code, which three things does `tape.gradient` take derivatives with respect to, and why do all three need updating?

## Links

- Previous: [[05 - Mean normalization]]
- Next: [[07 - Finding related items]]
