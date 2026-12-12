# Adding data

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 12 of 17 (7 min) — Arabic version: [[12 - Adding data - عربي]]

## Add the data you actually need

Getting more data of everything is slow and expensive. If error analysis showed pharma spam is the big problem, target that: for example, have labelers skim unlabeled email specifically to find more pharma spam. A modest amount of the right type of data can boost performance much more than a bit of everything.

## Data augmentation

Data augmentation creates new training examples by modifying existing ones, and is widely used for images and audio. For OCR (recognizing letters A–Z, not just digits 0–9), take an image of the letter A and rotate it a bit, enlarge or shrink it, change the contrast, or mirror it (that only works for some letters). A more advanced version puts a grid over the letter and randomly warps the grid, turning one image into many varied A's, all with the same label.

For speech, take a clean clip like "What is today's weather" and add background noise: crowd noise, car noise, or make it sound like a bad cell phone connection. One clip becomes three training examples. This was a critical technique in speech recognition work.

The chart below shows augmentation: one example turned into several distorted copies with the same label.

![](../Charts/chart-data-augmentation.png)

The tip that matters: distortions should be representative of what you expect in the test set. Warped letters and background noise look like real test conditions. Purely random noise — like adding per-pixel noise to the A until it looks like static — is usually not helpful, because test images rarely look like that.

## Data synthesis

Data synthesis goes further: create brand-new examples from scratch. For photo OCR (reading text in a photo, where you must recognize the letter in the middle of a small patch), you can type random text in a text editor using many different fonts, colors and contrasts, and screenshot it. The synthetic examples look surprisingly like real photo text, and you can generate a huge number of them. Writing the generator takes work, but the payoff can be large. Synthesis has been used mostly for computer vision, less for audio.

## Data-centric AI

For decades, research was mostly model-centric: download a dataset, hold it fixed, and improve the code. The algorithms we already have — linear and logistic regression, neural networks, decision trees — are already very good. So often a data-centric approach pays off more: engineering the data itself, whether that is collecting pharma spam, augmenting images and audio, or synthesizing examples.

## Try it yourself

1. For a cat-vs-dog image classifier, which augmentations are representative of the test set, and which would be useless random noise?
2. Error analysis shows your spam filter mostly misses phishing. How would you add data in a targeted way instead of collecting more of everything?

## Links

- Previous: [[11 - Error analysis]]
- Next: [[13 - Transfer learning using data from a different task]]
