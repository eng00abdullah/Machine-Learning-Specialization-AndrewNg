# TensorFlow implementation of content-based filtering

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 12 of 15 (5 min) — Arabic version: [[12 - TensorFlow implementation of content-based filtering - عربي]]

The practice lab has the full code; this short video walks through the key pieces of building the content-based filtering model in TensorFlow/Keras.

## Two small networks

The model has a user network and an item (movie) network. Each one is just a `Sequential` stack of dense layers, like the neural networks from earlier in the specialization. The hidden layers use ReLU, our default activation, and the final layer has 32 units, so each network outputs a 32-number vector: $v_u$ for the user and $v_m$ for the movie.

```python
user_network = tf.keras.Sequential([
    tf.keras.layers.Dense(hidden_units_1, activation='relu'),
    tf.keras.layers.Dense(hidden_units_2, activation='relu'),
    tf.keras.layers.Dense(32),
])

item_network = tf.keras.Sequential([
    tf.keras.layers.Dense(hidden_units_1, activation='relu'),
    tf.keras.layers.Dense(hidden_units_2, activation='relu'),
    tf.keras.layers.Dense(32),
])
```

## Feeding features in and normalizing

Next we tell Keras how the features flow into the two networks. The user features go through the user network to produce $v_u$, and then one extra step normalizes $v_u$ so its length (its L2 norm) is exactly 1. The same happens on the item side: item features go through the item network to produce $v_m$, which is also normalized to length 1. This normalization step was not mentioned in the earlier videos, but it makes the algorithm work a bit better in practice.

```python
user_input = tf.keras.layers.Input(shape=(num_user_features,))
vu = user_network(user_input)
vu = tf.keras.layers.Lambda(
    lambda x: tf.linalg.l2_normalize(x, axis=1))(vu)

item_input = tf.keras.layers.Input(shape=(num_item_features,))
vm = item_network(item_input)
vm = tf.keras.layers.Lambda(
    lambda x: tf.linalg.l2_normalize(x, axis=1))(vm)
```

## Dot product and the full model

The prediction is the dot product $v_u \cdot v_m$. Keras has a dedicated layer for this, `tf.keras.layers.Dot`, instead of the `Dense` layers used above. Finally we declare the whole model: inputs are the user features and the item features, output is that dot product. Training uses the mean squared error cost, same as before.

```python
output = tf.keras.layers.Dot(axes=1)([vu, vm])

model = tf.keras.Model(
    inputs=[user_input, item_input], outputs=output)
model.compile(optimizer=...,  # optimizer set in the lab
              loss=tf.keras.losses.MeanSquaredError())
```

That is really all the new syntax: two `Sequential` networks ending in 32 units, `l2_normalize` on both vectors, a `Dot` layer for the prediction, and a `Model` tying the two inputs to the one output. The lab puts these pieces together into the working implementation.

## Try it yourself

1. Why must the final layer of both networks have the same number of units (32 here)? What breaks if the user network outputs 32 numbers and the item network outputs 16?
2. Which layer computes the prediction, and what cost function is used to train the model?

## Links

- Previous: [[11 - Ethical use of recommender systems]]
- Next: [[13 - Reducing the number of features]]
