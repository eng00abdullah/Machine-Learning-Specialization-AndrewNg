# Full cycle of a machine learning project

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 14 of 17 (7 min) — Arabic version: [[14 - Full cycle of a machine learning project - عربي]]

## More than training a model

Training a model is only one part of building a useful ML system. Using speech recognition for voice search (searching the web by talking to your phone instead of typing) as the example, the full cycle is:

1. Scope the project: decide what you're building.
2. Collect data: decide what data you need — here, audio plus transcripts as labels — and go get it.
3. Train the model: train, run error analysis, and iteratively improve.
4. Deploy in production: make it available to users, then keep monitoring and maintaining it.

The chart below shows these stages and how you loop back between them.

![](../Charts/chart-project-cycle.png)

## The loop back to data

Error analysis or bias–variance analysis often sends you back from training to collecting more data — sometimes more of everything, sometimes more of one specific type. In the speech example, the model did badly when there was car noise in the background, so the fix was to get more speech data that sounds like it was recorded in a car, using data augmentation. You may go around the train → analyze → collect more data loop several times before the model is good enough to deploy. Even after deployment, you may loop back to training or data collection again, and data from real users (with permission) can itself become new training data.

## What deployment looks like

A common setup: the trained model lives in an inference server whose job is to make predictions. The mobile app sends the recorded audio clip to that server through an API call, and the server returns the predicted transcript $\hat{y}$. How much software engineering this takes depends on scale — serving a handful of users on a laptop is very different from serving hundreds of millions of users, which needs serious data-center resources, reliable and efficient predictions, and care about compute cost.

You also want to log the inputs $x$ and predictions $\hat{y}$ (where privacy and consent allow), mainly for monitoring. Data shifts over time: new celebrities become famous, elections bring new politicians, and suddenly users search for names that were never in the training set, so accuracy drops. Monitoring is how you notice, then retrain and update the model.

This whole practice — systematically building, deploying and maintaining ML systems so they stay reliable, scale well, are logged and monitored, and can be updated — is called MLOps (Machine Learning Operations). Sometimes a different team handles deployment, but the steps still have to be planned for.

## Try it yourself

1. Your deployed model slowly gets worse over a few months. Which stage of the cycle helps you notice, and what might you do next?
2. Why is error analysis sometimes a reason to go back to data collection instead of changing the model?

## Links

- Previous: [[13 - Transfer learning using data from a different task]]
- Next: [[15 - Fairness bias and ethics]]
