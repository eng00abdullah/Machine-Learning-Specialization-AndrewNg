# Practice Questions - Week 01

Answer each question first, then open the folded answer to check yourself.

## 1. Arthur Samuel was not a good checkers player, yet his program became better than him. How, and what general lesson does Ng draw from it?

> [!note]- Answer
> The program played tens of thousands of games against itself and learned which board positions tend to lead to wins versus losses, so it gained far more experience than Samuel. Lesson: the more opportunities you give a learning algorithm to learn, the better it performs — fewer games would have made it worse.

## 2. A system takes an email and outputs spam or not spam. What are x and y, and is this supervised or unsupervised? Regression or classification?

> [!note]- Answer
> x is the email, y is the spam/not-spam label. Supervised, because training examples come with the right answers. Classification, because the output is one of a small set of categories (two), not any number.

## 3. Your friend's 750 sq ft house: a straight-line fit says about $150,000, a curve says about $200,000. Why is this regression, and how should the choice between line and curve be made?

> [!note]- Answer
> Regression because the output is a number from infinitely many possibilities. The choice should be made systematically by the algorithm based on how well each fits the data — not by picking whichever gives your friend the better price.

## 4. In the breast cancer example with tumor size and age as inputs, what does the algorithm learn, and what changes if the output can be benign, cancer type 1, or cancer type 2?

> [!note]- Answer
> It learns a boundary line separating benign (circles, y=0) from malignant (crosses, y=1); a new patient on the benign side is predicted benign. With three possible outputs it is still classification — just three classes (0, 1, 2) instead of two.

## 5. Google News clusters hundreds of thousands of articles daily with no human telling it the topics. Why is this unsupervised, and what signal groups the panda articles together?

> [!note]- Answer
> Unsupervised because the articles come with no labels; the algorithm must find the structure itself, and topics change daily so humans cannot define them in advance. The panda articles share words like "panda", "twin", and "zoo", and the algorithm discovers on its own that those words signal the same story.

## 6. Name the three unsupervised learning types from this week and one use for each.

> [!note]- Answer
> Clustering — group similar points (Google News, market segmentation, DNA types). Anomaly detection — flag unusual events (fraud detection in finance). Dimensionality reduction — compress a big dataset into a much smaller one while losing as little information as possible.

## 7. In the Portland housing data, m = 47 and the first example is (2104, 400). What do m, x, y mean here, and why is the client's 1,250 sq ft house not in the training set?

> [!note]- Answer
> m is the number of training examples (47 houses). x is the input feature (size in sq ft), y is the output target (price in thousands of dollars), so (2104, 400) is a 2,104 sq ft house sold for $400,000. The client's house has not sold yet, so its true price is unknown — it is what the model predicts, about $220,000 from the fitted line.

## 8. What is the difference between y and y-hat, and between f(x) and f_{w,b}(x)?

> [!note]- Answer
> y is the true target value in the training set; y-hat is the model's estimate/prediction, which may or may not equal y. f_{w,b}(x) = wx + b spells out that the function depends on parameters w and b; f(x) is just shorthand for the same thing.

## 9. For f(x) = 0.5x + 1: what are the slope and y-intercept, and what is the prediction at x = 2? What line do you get with w = 0, b = 1.5?

> [!note]- Answer
> Slope w = 0.5, y-intercept b = 1 (where the line crosses the vertical axis). At x = 2, f(x) = 0.5(2) + 1 = 2. With w = 0, b = 1.5 the line is horizontal and always predicts 1.5.

## 10. Write the squared error cost function and explain the 1/(2m).

> [!note]- Answer
> J(w,b) = (1/2m) * sum over i=1..m of (f(x^(i)) - y^(i))^2. Dividing by m averages the squared error so the cost does not grow just because the dataset is bigger. The extra 2 is a convention that makes the derivative neater later (it cancels the 2 from the square); the cost works with or without it.

## 11. For f(x) = wx on (1,1), (2,2), (3,3): compute J(0.5) and J(0), and say which w minimizes J.

> [!note]- Answer
> J(0.5): squared errors (0.5-1)^2 + (1-2)^2 + (1.5-3)^2 = 3.5, divided by 2m = 6 gives about 0.58. J(0) = (1 + 4 + 9)/6 = 14/6, about 2.33. The minimum is at w = 1, where the line passes through all three points and J(1) = 0.

## 12. On a contour plot of J(w,b), one ellipse contains three points with different (w, b). What do they share? Where is the minimum, and what does w = -0.15, b = 800 look like as a line?

> [!note]- Answer
> Points on the same ellipse have exactly the same cost J, even with different parameters. The minimum is at the center of the smallest ellipse. w = -0.15, b = 800 is a downward-sloping line crossing the vertical axis at 800 — a bad fit, far from the minimum, high cost.

## 13. Gradient descent update: w := w - alpha * dJ/dw. You are on the left side of the minimum where the slope is -2 and alpha = 0.1. Does w increase or decrease, and by how much? What if alpha is far too large?

> [!note]- Answer
> w increases: w := w - 0.1 * (-2) = w + 0.2, moving right toward the minimum. If alpha is far too large, steps overshoot the minimum, the cost increases each step, and gradient descent can fail to converge or diverge. Too small an alpha still works, just very slowly.

## 14. Write the two derivative formulas for linear regression gradient descent, explain why there are no local-minimum traps, and say what "batch" means.

> [!note]- Answer
> dJ/dw = (1/m) sum (f(x^(i)) - y^(i)) x^(i) and dJ/db = (1/m) sum (f(x^(i)) - y^(i)) — same shape, the w version has the extra x^(i). The squared error cost is convex (a bowl) with a single global minimum, so with a reasonable alpha gradient descent always converges there regardless of the start. Batch means every step uses all m training examples, since the derivatives sum over the whole training set.
