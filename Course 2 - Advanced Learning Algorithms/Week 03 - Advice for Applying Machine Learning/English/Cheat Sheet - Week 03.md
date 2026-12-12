# Cheat Sheet - Week 03: Advice for Applying Machine Learning

Course: Advanced Learning Algorithms (Andrew Ng, Coursera)

## The core habit: diagnose before you invest

When a model makes unacceptably large errors, the possible next steps include more data, fewer features, more features, polynomial features, or changing $\lambda$. Some help, some waste months. A **diagnostic** is a test that tells you which direction is worth trying before you invest the time.

## Evaluate on data the model did not train on

Training error can be near zero for an overfit model (a 4th-order polynomial through 5 points) while generalization is poor. Split the data:

- Train/test: often 70/30 or 80/20.
- Train/CV/test: often 60/20/20. Train parameters on train, choose the model (degree, $\lambda$, architecture) by lowest $J_{cv}$, then report $J_{test}$ once.

For regression, evaluation error usually excludes the regularization term:

$$J_{train}=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}(f(\vec{x}^{(i)})-y^{(i)})^2$$

$$J_{cv}=\frac{1}{2m_{cv}}\sum_{i=1}^{m_{cv}}(f(\vec{x}_{cv}^{(i)})-y_{cv}^{(i)})^2, \qquad J_{test}=\frac{1}{2m_{test}}\sum_{i=1}^{m_{test}}(f(\vec{x}_{test}^{(i)})-y_{test}^{(i)})^2$$

For classification, use the fraction misclassified, or average logistic loss, on each split. If you select with the test set, the test error becomes optimistic; that is why CV exists.

## Bias and variance

| Pattern | Diagnosis | Meaning |
|---|---|---|
| $J_{train}$ high, $J_{cv}$ close to it | High bias (underfitting) | Model too simple / too regularized |
| $J_{train}$ low, $J_{cv}$ much higher | High variance (overfitting) | Model memorizes training data |
| Both gaps large vs baseline | High bias and high variance | Possible, hopefully uncommon |

As polynomial degree rises, $J_{train}$ keeps falling while $J_{cv}$ falls then rises. The minimum of $J_{cv}$ is the sweet spot.

## Regularization and lambda

Training cost includes the penalty:

$$J(\vec{w},b)=\frac{1}{2m}\sum_{i=1}^{m}(f(\vec{x}^{(i)})-y^{(i)})^2+\frac{\lambda}{2m}\sum_j w_j^2$$

Try values such as $\lambda=0,0.01,0.02,0.04,\dots,10$ (roughly doubling), pick the one with lowest $J_{cv}$, then measure $J_{test}$.

- $\lambda$ too large: parameters shrink toward 0, high bias, $J_{train}$ and $J_{cv}$ both high.
- $\lambda$ too small: little penalty, high variance, low $J_{train}$ but high $J_{cv}$.

## Baseline level of performance

Compare training error with what is achievable, not with zero. Baselines can come from human performance, a competing algorithm, or experience with similar systems.

Speech example: baseline (human) error 10.6%, training error 10.8%, CV error 14.8%. Avoidable bias is only $10.8-10.6=0.2$ points; the bigger problem is the $14.8-10.8=4.0$ point gap to CV, i.e. variance. If baseline is 10.6%, training 15.0%, CV 19.7%, both gaps (4.4 and 4.7) are large: high bias and high variance.

## Learning curves

Plot $J_{train}$ and $J_{cv}$ against training set size $m$. With tiny $m$, training error is low and CV error high. As $m$ grows, $J_{train}$ rises and $J_{cv}$ falls.

- High bias: curves converge at a high error. More data will not fix it; use a bigger model, more/better features, polynomial features, or smaller $\lambda$.
- High variance: a large gap remains but is closing. More data is likely to help; also try fewer features or larger $\lambda$.

## What to try next

| Fix | Helps mainly |
|---|---|
| More training examples | High variance |
| Smaller feature set | High variance |
| Additional features | High bias |
| Polynomial features | High bias |
| Decrease $\lambda$ | High bias |
| Increase $\lambda$ | High variance |

## Neural networks and bias/variance

A large network can fit the training set very well (low bias). With appropriate regularization, a larger network usually does at least as well as a smaller one; the main costs are computation. Practical loop: train; if $J_{train}$ is high, enlarge the network; if $J_{cv}\gg J_{train}$, get more data or regularize more; repeat. Regularization in the video uses $\lambda$ around 0.01 as an example starting point, still chosen by CV.

## Iterative development and error analysis

Development is a loop: choose architecture/data/hyperparameters, train, run diagnostics (bias/variance, error analysis), decide the next change, repeat. Starting quickly with a simple system and iterating usually beats designing everything upfront, especially when the problem is new.

Error analysis: manually inspect misclassified CV examples and count categories. Spam example: 500 CV emails, 100 misclassified; among the errors, 21 pharmaceutical spam, 18 phishing, 7 unusual routing, 3 deliberate misspellings. Fixing misspellings can remove at most 3 of 100 errors, so prioritize bigger categories. If errors number about 1,000, sample roughly 100-200 to inspect.

## Adding data and augmentation

More data helps mainly when variance is the problem. Collect targeted data for the error categories that matter. **Data augmentation** creates realistic transformed copies with the same label: shifts, rotations, scaling, contrast changes, background noise for audio. The transformations must reflect real variation; random noise that never occurs in deployment does not help much. Data synthesis is the related idea of generating new examples artificially.

## Transfer learning

Reuse a network pre-trained on a large related dataset with the same input type. Example: 1,000,000 images, 1,000 classes, then digits 0-9. Copy early layers $W^{[1]},\dots,W^{[4]}$, replace the 1,000-unit output with 10 units.

- Option 1: freeze copied layers, train only the new output layer. Better with very little data.
- Option 2: fine-tune all parameters, initialized from pre-training. Better with more data.

Step 1 is supervised pre-training; step 2 is fine-tuning. You can download someone else's pre-trained network (ImageNet, BERT, GPT-style models). Sometimes as few as about 50 images can work after pre-training, but it is not a panacea.

## Full project cycle

Scope the project, collect data, train the model, deploy it, then monitor and maintain it. Deployment often means an inference server behind an API that receives $\vec{x}$ and returns $\hat{y}$. Log inputs and predictions, watch for data shift (the world changes: new celebrities, new slang, new camera types), and feed failures back into data collection and retraining. This operational side is often called MLOps.

## Fairness, bias, and ethics

Models can discriminate (hiring tools, loan decisions, face recognition trained on mug shots), reinforce stereotypes, and be misused (undisclosed deepfakes, engagement-maximizing toxic content, fake-comment bots, fraud and spam). There is no short checklist that guarantees fairness. Useful practices: diverse team, read the literature and standards, audit performance by subgroup before deployment, plan mitigation and rollback, and keep monitoring after deployment. The stakes matter: misclassifying coffee beans is not like denying someone a loan.

## Skewed datasets: precision, recall, F1

If only 0.5% of patients have a rare disease, always predicting $\hat{y}=0$ gets 99.5% accuracy and is useless. Accuracy is misleading when classes are very skewed.

Confusion matrix example: TP=15, FP=5, FN=10, TN=70.

$$\text{Precision}=\frac{TP}{TP+FP}=\frac{15}{15+5}=0.75$$

$$\text{Recall}=\frac{TP}{TP+FN}=\frac{15}{15+10}=0.60$$

Precision: of the patients predicted positive, how many really are. Recall: of the patients who really are positive, how many we found. Always predicting 0 gives recall 0.

Threshold tradeoff: predict 1 when $f(\vec{x})\ge$ threshold. Raising the threshold (0.5 to 0.7 or 0.9) increases precision and lowers recall; lowering it (to 0.3) does the reverse. Choose based on the cost of false positives vs false negatives, or automatically with F1:

$$F_1=\frac{1}{\frac12\left(\frac1P+\frac1R\right)}=\frac{2PR}{P+R}$$

F1 is the harmonic mean; it emphasizes whichever of precision/recall is lower. Video example: $(P,R)=(0.5,0.4)\Rightarrow F_1=0.444$; $(0.7,0.1)\Rightarrow0.175$; $(0.02,1.0)\Rightarrow0.0392$. Plain averaging would misleadingly favor the last one.
