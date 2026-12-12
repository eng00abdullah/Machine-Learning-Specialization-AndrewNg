# Practice Questions - Week 03

Answer each question first, then open the folded answer to check yourself.

## 1. Your regularized linear regression for house prices has unacceptably large errors. List six things you could try next, and say what a diagnostic is for.

> [!note]- Answer
> Get more training examples; use a smaller feature set; get additional features; add polynomial features; decrease lambda; increase lambda. A diagnostic is a test you run to gain insight into what is or is not working, so you invest time in changes likely to help instead of guessing — e.g. it can tell you whether collecting more data for months is worthwhile.

## 2. Why is training error alone a bad way to evaluate a model? Use the polynomial example.

> [!note]- Answer
> A flexible model can fit the training data almost perfectly and still generalize badly: a 4th-order polynomial through 5 training points has near-zero training error but is a poor model for new houses. You must measure error on examples the model did not train on (test/CV sets).

## 3. You have 10 examples split 70/30. What are m_train and m_test, and what split would you use with a CV set? Why not select the model on the test set?

> [!note]- Answer
> m_train=7, m_test=3. With cross-validation a common split is 60% train / 20% CV / 20% test. You select degree/lambda/architecture by lowest J_cv and only then report J_test; selecting on the test set makes the test error an optimistic estimate of generalization.

## 4. Write J_train, J_cv and J_test for regression. Does the evaluation error include the regularization term?

> [!note]- Answer
> Each is (1/(2m)) times the sum of squared errors on its own split: J_train over m_train training examples, J_cv over m_cv CV examples, J_test over m_test test examples. Evaluation errors normally exclude the regularization term; the penalty belongs to the training cost being minimized.

## 5. Diagnose: (a) J_train=12%, J_cv=13%. (b) J_train=1%, J_cv=11%. Name the problem and two fixes for each.

> [!note]- Answer
> (a) High bias/underfitting: training error itself is high and CV is close. Fixes: bigger model/more features/polynomial features, decrease lambda. (b) High variance/overfitting: low training error, much higher CV error. Fixes: more training data, fewer features, increase lambda.

## 6. As polynomial degree d increases, sketch in words how J_train and J_cv behave, and where you pick d.

> [!note]- Answer
> J_train decreases monotonically (more flexibility always fits training data better). J_cv decreases at first, reaches a minimum at an intermediate degree, then increases as the model overfits. Pick the degree with the lowest J_cv, then evaluate that model on the test set.

## 7. You sweep lambda = 0, 0.01, 0.02, 0.04, ..., 10. How do you choose lambda, and what do the two extremes look like?

> [!note]- Answer
> Train with each lambda, compute J_cv for each, choose the lambda with lowest J_cv, then report J_test. Lambda too large shrinks parameters toward zero: high bias, both errors high. Lambda too small barely penalizes: high variance, low J_train but high J_cv.

## 8. Speech recognition: human baseline error 10.6%, J_train=10.8%, J_cv=14.8%. Is this mainly bias or variance? What if J_train=15.0% and J_cv=19.7%?

> [!note]- Answer
> Mainly variance: avoidable bias is only 10.8-10.6=0.2 points, while the gap to CV is 4.0 points. In the second case both gaps are large (4.4 and 4.7), so the algorithm has high bias and high variance. The lesson: compare training error with an achievable baseline, not with zero.

## 9. Describe the two learning-curve shapes and what each tells you about collecting more data.

> [!note]- Answer
> High bias: J_train and J_cv converge at a high error as m grows — more data will not fix it; change the model/features/lambda. High variance: J_train is much lower than J_cv and the gap is still closing — more training data is likely to help (also consider fewer features or larger lambda).

## 10. Fill the table: more data, fewer features, more features, polynomial features, decrease lambda, increase lambda — which problem does each mainly fix?

> [!note]- Answer
> More training examples: high variance. Smaller feature set: high variance. Additional features: high bias. Polynomial features: high bias. Decrease lambda: high bias. Increase lambda: high variance.

## 11. How do bias/variance ideas change for large neural networks, and what is the practical loop?

> [!note]- Answer
> A large network can drive training error very low (low bias), and with appropriate regularization a larger network usually does at least as well as a smaller one — the main cost is computation. Loop: train; if J_train is high, use a bigger network; if J_cv is much higher than J_train, get more data or regularize more; repeat.

## 12. Spam filter: 500 CV emails, 100 misclassified. Error counts: pharmaceutical spam 21, phishing 18, unusual routing 7, deliberate misspellings 3. What do you work on first and why? What if 1,000 errors?

> [!note]- Answer
> Work on the biggest categories first (pharmaceutical spam, phishing): even a perfect misspelling detector removes at most 3 of 100 errors. Error analysis means manually inspecting misclassified CV examples and counting categories to prioritize. With about 1,000 errors, randomly sample roughly 100-200 to inspect.

## 13. Explain transfer learning with the digits example: what is copied, what is replaced, Option 1 vs Option 2, and the two step names.

> [!note]- Answer
> Pre-train on a large related dataset with the same input type (1,000,000 images, 1,000 classes), copy early layers W[1]..W[4], replace the 1,000-unit output layer with 10 units for digits 0-9. Option 1 freezes copied layers and trains only the output (very little data); Option 2 fine-tunes all parameters initialized from pre-training (more data). Step 1 is supervised pre-training, step 2 is fine-tuning. You can download pre-trained networks (ImageNet/BERT/GPT-style); sometimes about 50 images suffice, but it is not a panacea.

## 14. Rare disease, 0.5% prevalence. Why is 99% accuracy unimpressive? With TP=15, FP=5, FN=10, TN=70 compute precision, recall, F1. What does raising the threshold from 0.5 to 0.9 do?

> [!note]- Answer
> Always predicting y=0 already gets 99.5% accuracy with recall 0, so accuracy is misleading on skewed data. Precision=15/(15+5)=0.75, recall=15/(15+10)=0.60, F1=2PR/(P+R)=2(0.75)(0.60)/1.35=0.667. Raising the threshold predicts positive only when very confident: precision rises, recall falls. F1 (harmonic mean) balances the two and emphasizes whichever is lower; in the video (0.5,0.4)->0.444 beats (0.7,0.1)->0.175 and (0.02,1.0)->0.0392.
