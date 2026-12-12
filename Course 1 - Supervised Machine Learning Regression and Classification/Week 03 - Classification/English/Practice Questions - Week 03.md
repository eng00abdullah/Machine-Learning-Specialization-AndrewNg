# Practice Questions - Week 03

Answer each question first, then open the folded answer to check yourself.

## 1. A system flags online transactions as fraudulent or not. What kind of problem is this, what are the classes, and which one is the positive class?

> [!note]- Answer
> Binary classification: y takes only two values. Fraudulent is conventionally y = 1, the positive class (presence of fraud); not fraudulent is y = 0, the negative class. Positive/negative means presence/absence, not good/bad, and the assignment could be swapped.

## 2. You fit linear regression to tumor size vs malignant (0/1) with a 0.5 threshold and it works. Then one patient with a huge malignant tumor joins the training set and predictions get worse. Why?

> [!note]- Answer
> The far-away point tilts the best-fit line toward itself, so where the line crosses 0.5 moves right. The decision boundary shifts right even though that example should not change how smaller tumors are classified, so some malignant tumors are now predicted benign. Linear regression also predicts values below 0 and above 1, which makes no sense for categories.

## 3. Logistic regression has "regression" in the name. Is it a regression algorithm? What does it output?

> [!note]- Answer
> No — the name is historical. It is a classification algorithm for binary classification. It outputs a number between 0 and 1, interpreted as P(y = 1 | x); the label y itself is only ever 0 or 1.

## 4. Write the sigmoid function and evaluate g(0). What happens as z gets very large positive, and very large negative?

> [!note]- Answer
> g(z) = 1 / (1 + e^-z). g(0) = 1 / (1 + 1) = 0.5. Large positive z: e^-z is tiny, so g(z) approaches 1. Large negative z: e^-z is huge, so g(z) approaches 0. The output is always between 0 and 1.

## 5. A logistic model outputs f(x) = 0.7 for a tumor. What does that mean, and what is the model's implied probability the tumor is benign?

> [!note]- Answer
> The model estimates a 70% chance that y = 1 (malignant) given the tumor size. Since y is 0 or 1, the probabilities add to 1, so the chance of benign (y = 0) is 30%.

## 6. Write the logistic regression model f_{w,b}(x) in full, naming the two steps.

> [!note]- Answer
> Step 1: z = w.x + b (the linear part). Step 2: f_{w,b}(x) = g(z) = 1 / (1 + e^-(w.x + b)), passing z through the sigmoid.

## 7. With threshold 0.5, when exactly does logistic regression predict y-hat = 1? Prove it from the sigmoid's shape.

> [!note]- Answer
> Predict 1 when f(x) >= 0.5. f(x) = g(z) >= 0.5 exactly when z >= 0 (g(0) = 0.5 and g is increasing). So predict 1 exactly when w.x + b >= 0, and 0 when w.x + b < 0.

## 8. Parameters w1 = 1, w2 = 1, b = -3. What is the decision boundary, and what is predicted for (x1, x2) = (1, 1) and (2, 2)?

> [!note]- Answer
> The boundary is where z = x1 + x2 - 3 = 0, the line x1 + x2 = 3. For (1, 1): z = -1 < 0, predict 0 (f(x) below 0.5). For (2, 2): z = 1 >= 0, predict 1 (f(x) above 0.5).

## 9. How do you get a circular decision boundary from logistic regression, and when is the boundary always a straight line?

> [!note]- Answer
> Use polynomial features: z = w1 x1^2 + w2 x2^2 + b with w1 = w2 = 1, b = -1 gives boundary x1^2 + x2^2 = 1, a circle — predict 1 outside, 0 inside. Higher-order terms give ellipses and irregular shapes. With only the raw features x1, x2, ... the boundary z = 0 is always a straight line.

## 10. Why is squared error a bad cost function for logistic regression, even though it worked for linear regression?

> [!note]- Answer
> With a linear f, squared error cost is convex — a bowl with one global minimum. With the sigmoid inside f, squared error becomes non-convex and wiggly with many local minima, so gradient descent can get stuck. The logistic loss makes the cost convex again.

## 11. True label y = 1. Compute the logistic loss when f(x) = 0.5 and when f(x) = 0.1. What happens as f(x) approaches 0?

> [!note]- Answer
> Loss = -log(f(x)). f = 0.5 gives -log(0.5) ≈ 0.69. f = 0.1 gives -log(0.1) ≈ 2.30. As f(x) approaches 0 the loss approaches infinity — the model is strongly penalized for confidently predicting the wrong class. The y = 0 case mirrors this with -log(1 - f(x)).

## 12. Write the simplified loss and the full cost J(w, b), and explain why the one-line loss equals the two-case version.

> [!note]- Answer
> L(f(x), y) = -y log(f(x)) - (1 - y) log(1 - f(x)). If y = 1 the (1 - y) term is 0 and vanishes, leaving -log(f(x)); if y = 0 the y term vanishes, leaving -log(1 - f(x)). Cost: J(w, b) = -(1/m) sum over i of [y^(i) log(f(x^(i))) + (1 - y^(i)) log(1 - f(x^(i)))]. It comes from maximum likelihood estimation and is convex.

## 13. Write the gradient descent derivatives for logistic regression. They look identical to linear regression — so what is actually different? Name two practical tips from the video.

> [!note]- Answer
> dJ/dw_j = (1/m) sum (f(x^(i)) - y^(i)) x_j^(i) and dJ/db = (1/m) sum (f(x^(i)) - y^(i)). The difference hides in f: linear regression f(x) = w.x + b, logistic f(x) = g(w.x + b) with the sigmoid. Tips: simultaneous updates; monitor J vs iterations for convergence; vectorize for speed; feature scaling to similar ranges speeds convergence; scikit-learn can train it for you.

## 14. Write the regularized logistic cost and its w_j derivative. What is not regularized, and what does increasing lambda do to the boundary and the weights?

> [!note]- Answer
> J(w, b) = logistic cost + (lambda / 2m) sum_{j=1}^{n} w_j^2. Derivative: dJ/dw_j = (1/m) sum (f(x^(i)) - y^(i)) x_j^(i) + (lambda / m) w_j. b is not regularized, so its update is unchanged. Larger lambda penalizes large weights more, shrinking |w| and making the decision boundary smoother and less overfit; lambda = 0 is plain logistic regression.
