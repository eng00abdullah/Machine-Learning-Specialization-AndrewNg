# Practice Questions - Week 01

Answer each question first, then open the folded answer to check yourself.

## 1. What is the difference between inference and training, and which one is this week about?

> [!note]- Answer
> Inference is using an already-trained neural network to make predictions — for example, downloading parameters someone else trained and running forward propagation on your data. Training is learning the parameters yourself from a labeled training set X, Y. Week 1 is inference; training comes in Week 2.

## 2. Neural network ideas are decades old. Why did they only take off in the last decade or so?

> [!note]- Answer
> Two forces: data and compute. Digital data exploded (internet, phones, digital records), and traditional algorithms like logistic/linear regression plateau — more data barely helps them — while large neural networks keep improving with more data. At the same time, faster hardware, especially GPUs, made training large networks practical.

## 3. In the demand prediction example, what are the four input features, what do the three hidden units represent, and why is that layer called "hidden"?

> [!note]- Answer
> Features: price, shipping cost, marketing, material quality. Hidden units: affordability (mainly price + shipping), awareness (mainly marketing), perceived quality (mainly price + material). It is called hidden because the training set gives you x and y but never the correct values of affordability, awareness, and perceived quality — those are hidden.

## 4. Ng says a neural network is like logistic regression that learns its own features. Explain using the demand example.

> [!note]- Answer
> Cover the left half of the network: the output unit is plain logistic regression, but its inputs are affordability, awareness, and perceived quality instead of the raw features. Those intermediate features are learned from data rather than engineered by hand (unlike Course 1's manual frontage x depth feature), and you do not even need to decide in advance what the hidden units compute.

## 5. A 1000x1000 face image becomes a feature vector of how many numbers, and what does each hidden layer typically learn?

> [!note]- Answer
> 1000 x 1000 = 1,000,000 pixel intensity values (0-255). Layer 1 learns short edges at various orientations in small windows; layer 2 groups edges into face parts (eye, nose corner, ear) in bigger windows; layer 3 aggregates parts into whole face shapes. Nobody programmed these detectors — the network learns them from data. Trained on cars instead, it learns car parts and shapes.

## 6. In the demand network, a^[1] = [0.3, 0.7, 0.2] and a^[2] = 0.84. What does each number mean, and what is the binary prediction?

> [!note]- Answer
> a^[1] is layer 1's activation vector: 0.3 affordability, 0.7 awareness, 0.2 perceived quality. a^[2] = 0.84 is the output layer's single activation: 84% probability of being a top seller. Thresholding at 0.5 gives y-hat = 1.

## 7. Write the general formula for the activation of unit j in layer l, and explain every index. What is a^[0]?

> [!note]- Answer
> a^[l]_j = g(w^[l]_j . a^[l-1] + b^[l]_j). Superscript [l] is the layer, subscript j is the unit within that layer, and the dot product is with the previous layer's activation vector a^[l-1]. a^[0] is just another name for the input vector x, so the same formula works for layer 1. g is the activation function (sigmoid this week).

## 8. A network has an input layer, hidden layers of 25 and 15 units, and a 1-unit output layer (the digit example). How many layers is it, and what are the shapes through forward propagation?

> [!note]- Answer
> It is a 3-layer network (hidden + output counted, input not counted). x has 64 numbers (8x8 image), a^[1] has 25, a^[2] has 15, a^[3] is a scalar. Forward propagation computes them left to right; threshold a^[3] at 0.5 for the binary digit label.

## 9. In TensorFlow code, what does Dense(units=3, activation="sigmoid") create, and what does layer_1(x) do? Why is x written with double square brackets?

> [!note]- Answer
> Dense creates a dense (fully connected) layer with 3 units using the sigmoid activation function. The layer object is a function: layer_1(x) applies it to the input and returns the 3 activations. Double brackets make x a 1x2 matrix (one row = one example, two columns = two features), because TensorFlow represents data as 2D matrices for efficiency on large datasets.

## 10. What shapes are `np.array([[200, 17]])`, `np.array([[200], [17]])`, and `np.array([200, 17])`? What is a tensor, and how do you convert one back to NumPy?

> [!note]- Answer
> 1x2 row vector, 2x1 column vector, and a 1D array with no rows/columns (Course 1 style). A tensor is TensorFlow's container for matrices (a1 prints with shape (1, 3), dtype float32). Convert back with a1.numpy().

## 11. Rewrite this explicit code in the Sequential style, and name the calls for training and inference: layer_1 = Dense(3, sigmoid); a1 = layer_1(x); layer_2 = Dense(1, sigmoid); a2 = layer_2(a1).

> [!note]- Answer
> model = Sequential([Dense(units=3, activation="sigmoid"), Dense(units=1, activation="sigmoid")]) — layers go directly inside Sequential without layer_1/layer_2 variables. Training: model.compile(...) then model.fit(X, y). Inference: model.predict(X_new), which runs forward propagation for you.

## 12. In the from-scratch dense(a_in, W, b) function, why is units = W.shape[1], and what does W[:, j] give you?

> [!note]- Answer
> W stacks each unit's weight vector as a column, so the number of columns (shape[1]) equals the number of units in the layer. W[:, j] extracts the j-th column — unit j's parameter vector — which is dotted with a_in, plus b[j], then passed through the sigmoid.

## 13. Coffee example: x = [200, 17], layer 1 parameters w1_1=[1,-2], b=-1; w1_2=[-3,4], b=1; w1_3=[5,-6], b=2. Compute z^[1] and a^[1]. Why does a^[1] come out as exactly [1, 0, 1]?

> [!note]- Answer
> z1 = 200(1) + 17(-2) - 1 = 165; z2 = 200(-3) + 17(4) + 1 = -531; z3 = 200(5) + 17(-6) + 2 = 900. So z^[1] = [165, -531, 900] and a^[1] = sigmoid of that. sigmoid(165) and sigmoid(900) are so close to 1, and sigmoid(-531) so close to 0, that they round to exactly [1, 0, 1].

## 14. Matrix multiplication: compute [1,2] . [3,4]; then A^T W where A^T has rows [1,2] and [-1,-2] and W has columns [3,4] and [5,6]. State the shape rule and check (3x2) @ (2x4).

> [!note]- Answer
> Dot product: 1x3 + 2x4 = 11. A^T W: row 1 gives [11, 17] (1x3+2x4=11, 1x5+2x6=17); row 2 gives [-11, -17]. So A^T W = [[11, 17], [-11, -17]]. Shape rule: (m x n) @ (n x p) = (m x p) — inner dimensions must match because dot products need equal-length vectors; output takes the outer dimensions. (3x2) @ (2x4) is valid and gives 3x4.
