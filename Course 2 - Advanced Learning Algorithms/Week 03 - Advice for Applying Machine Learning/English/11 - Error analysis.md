# Error analysis

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 11 of 17 (11 min) — Arabic version: [[11 - Error analysis - عربي]]

## Look at the mistakes by hand

After bias and variance, error analysis is probably the second most important diagnostic. The idea is simple: manually look through examples your algorithm gets wrong, group them by common traits, and count.

Say $m_{cv} = 500$ and the spam classifier misclassifies 100 of them. Go through those 100 and tally categories. In the example the counts come out like: 21 pharmaceutical spam (selling medicines), 18 phishing emails (trying to steal passwords), 7 with unusual email routing, and only 3 with deliberate misspellings. Some spam also hides its message inside an embedded image.

The chart below shows those counts: pharma spam and phishing dominate, misspellings are tiny.

![](../Charts/chart-error-analysis.png)

The lesson is about priorities. Even a perfect misspelling detector would fix only 3 of the 100 errors, so it should not be top of the list. Andrew tells this story against himself: he once spent a lot of time building misspelling detection for spam, only to realize later that the net impact was small — exactly what error analysis would have shown upfront.

## Details of the process

Categories can overlap: one email can be pharma spam, have unusual routing, and be phishing at the same time, so it gets counted in several categories. And if the cross-validation set is big — say 5,000 examples with 1,000 misclassified — you do not need to read all 1,000. Sample about 100, maybe a couple hundred; that is usually enough to see the common error types.

The counts then inspire concrete next steps. Lots of pharma spam suggests collecting more pharma spam examples specifically, or adding features for drug and product names. Lots of phishing suggests features from the URLs in the email, or more phishing data. Combined with bias/variance analysis (which tells you whether more data helps at all), this screens which changes are promising.

One limitation: error analysis is much easier for problems humans are good at, like reading email. For something like predicting which ads a person will click, you cannot look at an example and say why the algorithm got it wrong, so it is harder. Where it applies, though, it can save months of fruitless work.

## Try it yourself

1. Your classifier misclassifies 100 emails; 40 are phishing and 2 have deliberate misspellings. A teammate wants to build a misspelling detector first. What does error analysis say?
2. Why is sampling ~100 misclassified examples usually enough instead of reading all 1,000?

## Links

- Previous: [[10 - Iterative loop of ML development]]
- Next: [[12 - Adding data]]
