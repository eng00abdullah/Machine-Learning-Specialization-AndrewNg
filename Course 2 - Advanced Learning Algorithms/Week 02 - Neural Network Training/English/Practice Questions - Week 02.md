# Practice Questions - Week 02

Answer each question first, then open the folded answer to check yourself.

## 1. What are the three steps to train a neural network in TensorFlow, and what does each specify?

> [!note]- Answer
> 1) Specify the model with Sequential/Dense — the architecture, i.e. how the output is computed from the input and parameters (forward prop). 2) Compile with a loss function (e.g. BinaryCrossentropy); averaging the loss over the training set defines the cost J(W,B). 3) Fit with model.fit(X, y, epochs=...) to minimize the cost over all parameters; epochs is the number of learning-algorithm steps.

## 2. Write the binary crossentropy loss for one example. What do 'binary' and 'crossentropy' mean, and what loss would you use for regression instead?

> [!note]- Answer
> loss = -y log f(x) - (1-y) log(1-f(x)), the same as logistic regression. Crossentropy is the statistical name of the function; binary because y is 0 or 1. For regression use squared error, (1/2)(f(x)-y)^2, i.e. MeanSquaredError in TensorFlow.

## 3. Why is sigmoid a poor activation for a hidden unit representing 'awareness' in the demand example? What replaces it?

> [!note]- Answer
> Sigmoid caps the activation in [0,1], but awareness is not binary — it can be small, large, or viral, i.e. any non-negative number. ReLU, g(z)=max(0,z), allows any non-negative activation.

## 4. Choose output-layer activations: (a) spam/not spam, (b) change in stock price tomorrow, (c) house price. Justify each.

> [!note]- Answer
> (a) Sigmoid — binary classification, output is P(y=1). (b) Linear — y can be positive or negative. (c) ReLU — y is non-negative, and ReLU outputs only non-negative values.

## 5. Why is ReLU the default for hidden layers instead of sigmoid? Give both reasons from the video.

> [!note]- Answer
> 1) It is cheaper to compute: max(0,z) versus an exponential and reciprocal. 2) More importantly, ReLU is flat only on the left, while sigmoid is flat on both sides; flat regions give tiny gradients and slow gradient descent.

## 6. Show that a network with linear activations everywhere is just linear regression. What if only the output is sigmoid?

> [!note]- Answer
> a1 = w1x+b1; a2 = w2a1+b2 = (w2w1)x + (w2b1+b2) = wx+b with w=w2w1, b=w2b1+b2 — a linear function, so extra layers add nothing. Linear hidden layers with a sigmoid output collapse to logistic regression, 1/(1+e^-(w.x+b)).

## 7. Softmax outputs a1=0.30, a2=0.20, a3=0.15 for a 4-class problem. What is a4, and why? Write the general softmax formula.

> [!note]- Answer
> a4 = 0.35, because the probabilities must sum to 1. In general z_j = w_j.x + b_j and a_j = e^{z_j} / sum_{k=1}^{N} e^{z_k} = P(y=j|x).

## 8. What is the softmax loss when the true label is y=j? Why does it push training in the right direction?

> [!note]- Answer
> loss = -log a_j, using only the true class's probability. -log a_j is near 0 when a_j is near 1 and grows steeply as a_j shrinks, so minimizing it forces the model to assign high probability to the true class.

## 9. How does a softmax output layer differ from sigmoid/ReLU output units? What loss name does TensorFlow use, and what do its two adjectives mean?

> [!note]- Answer
> Each softmax activation depends on all the z values at once (that is what makes them sum to 1), whereas sigmoid/ReLU/linear act element-wise. The loss is SparseCategoricalCrossentropy: categorical because y is a category, sparse because each example has exactly one category.

## 10. What does from_logits=True do, why is it recommended, and what does the model output when you use it?

> [!note]- Answer
> The output layer becomes linear and outputs logits z; the softmax/sigmoid is folded into the loss so TensorFlow can rearrange the expression and avoid huge e^z or tiny e^{-z}, reducing floating-point round-off. The model outputs logits, not probabilities — apply softmax/sigmoid yourself at prediction time.

## 11. Multiclass vs multi-label: define both with an example, and state the output layer for each.

> [!note]- Answer
> Multiclass: y is one of N categories (digit 0-9) — softmax output layer, probabilities sum to 1. Multi-label: several labels can apply at once (car, bus, pedestrian in one photo), y is a vector — sigmoid on each output unit, outputs need not sum to 1 (or separate networks).

## 12. How does Adam differ from gradient descent? What initial learning rate does the video use, and what should you do with it?

> [!note]- Answer
> Adam keeps a separate learning rate per parameter: increase it when the parameter keeps moving in the same direction, decrease it when it oscillates. It still needs an initial global rate (1e-3 in the video); try a few larger/smaller values. It is more robust to the choice and usually much faster — the de facto standard.

## 13. In the EKG convolutional example, describe the layers and window sizes. What are the two benefits of convolutional layers?

> [!note]- Answer
> 100 inputs; first conv layer 9 units each seeing a window of 20 (x1-x20, x11-x30, ..., x81-x100); second conv layer 3 units each seeing 5 activations; sigmoid output. Benefits: faster computation and often less training data needed / less prone to overfitting.

## 14. For J(w)=w^2, find the derivative at w=3, 2, -3 using the epsilon idea, and state the general formula. Then explain why backprop on a computation graph costs about n+p steps, not n x p.

> [!note]- Answer
> Nudging w by epsilon: at w=3, J rises about 6 epsilon, derivative 6; w=2 gives 4; w=-3 gives -6 (J falls). In general dJ/dw = 2w. Backprop goes right-to-left reusing intermediate derivatives (e.g. dJ/da computed once, used for both dJ/dw and dJ/db), so all p parameter derivatives cost about n+p steps instead of redoing forward prop per parameter (n x p).
