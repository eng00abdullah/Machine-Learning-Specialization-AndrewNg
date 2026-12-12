# Supervised learning part 1

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 4 of 20 (6 min) — Arabic version: [[04 - Supervised learning part 1 - عربي]]

## Supervised learning = learning x to y

Supervised learning algorithms learn input-to-output mappings, written x → y. The key characteristic: you give the algorithm examples that include the right answers — the correct label y for each input x. By seeing enough (x, y) pairs, it learns to take a new x alone and predict y reasonably accurately. Ng estimates about 99% of the economic value ML creates today comes from supervised learning.

Examples of x → y:

| Input x | Output y | Application |
|---|---|---|
| email | spam or not spam | spam filter |
| audio clip | text transcript | speech recognition |
| English text | Spanish/Arabic/... text | machine translation |
| ad info + user info | click or not | online advertising |
| image + radar | position of other cars | self-driving |
| photo of a product | defect or not | visual inspection |

Online advertising is probably the most lucrative form: showing you ads you are slightly more likely to click drives a lot of revenue.

## Housing prices: the running example

Plot house size (square feet) on the horizontal axis and price (thousands of dollars) on the vertical axis. A friend's house is 750 square feet; what is it worth?

- Fit a straight line to the data, read off the line: about $150,000.
- Fit a curve instead: closer to $200,000.

Later you learn how the algorithm systematically chooses the most appropriate line or curve — not whichever gives your friend the best price.

This is supervised learning because every house in the dataset comes with its right answer, the price y.

## Regression

Housing price prediction is **regression**: predicting a number out of infinitely many possible numbers (150,000, 70,000, 183,000, anything in between). The second major type of supervised learning, classification, is next.

## Try it yourself

1. For a spam filter, what are x and y? For speech recognition?
2. Why is predicting a house price regression and not classification?

## Links

- Previous: [[03 - What is machine learning]]
- Next: [[05 - Supervised learning part 2]]
