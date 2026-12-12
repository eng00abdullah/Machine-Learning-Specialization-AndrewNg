# Finding unusual events

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 01: Unsupervised Learning
Video 8 of 13 (12 min) — Arabic version: [[08 - Finding unusual events - عربي]]

## The idea

**Anomaly detection** learns from an unlabeled dataset of normal events, then raises a flag when a new event looks unusual compared to what it has seen.

Example: aircraft engines. After an engine is manufactured, measure features like $x_1$ = heat generated and $x_2$ = vibration intensity. Manufacturers rarely make bad engines, so most of the $m$ collected examples are normal. When a new engine comes off the line with features $x_{\text{test}}$, we want to know: does it look like the previous engines, or is something weird about it that means it should be inspected more carefully before being installed in an airplane?

Plotted on the $x_1$–$x_2$ plane, a new engine landing among the previous points looks fine; one landing far away from all of them looks like an anomaly.

## Density estimation

The most common approach is **density estimation**: build a model $p(x)$ of the probability of the features. Regions where many training examples lie get high probability; regions far from the data get low probability. Picture ellipses around the cloud of points — the innermost ellipse is the most likely region, and probability drops as you move outward.

The chart below shows those probability ellipses around the normal examples, with a far-away point that would be flagged.

![](../Charts/chart-anomaly-ellipses.png)

Then for a new example, compute $p(x_{\text{test}})$ and compare it to a small threshold $\varepsilon$ (epsilon):

$$p(x_{\text{test}}) < \varepsilon \;\Rightarrow\; \text{flag as anomaly}$$

$$p(x_{\text{test}}) \geq \varepsilon \;\Rightarrow\; \text{looks okay}$$

## Applications

- **Fraud detection.** Features of a user's activity: how often they log in, pages visited, transactions made, forum posts, typing speed. Model typical behavior with $p(x)$; if a user looks anomalous, usually you do not shut the account automatically — you ask a security team to look closer, or add checks like phone verification or a captcha. Also used for fake accounts and unusual financial transactions.
- **Manufacturing.** Checking whether a newly made unit — aircraft engine, printed circuit board, smartphone, motor — behaves strangely before it ships to a customer.
- **Data centers.** Features of a machine: memory use, disk accesses per second, CPU load, even ratios like CPU load to network traffic. A machine behaving very differently from the others might have a failing disk or network card, or might have been hacked.

To build $p(x)$ we need the Gaussian distribution, which is the next video.

## Try it yourself

1. A new engine has $p(x_{\text{test}}) = 0.001$ and $\varepsilon = 0.01$. Is it flagged? What if $p(x_{\text{test}}) = 0.05$?
2. For fraud detection, why flag an account for a closer look instead of closing it automatically?

## Links

- Previous: [[07 - Choosing the number of clusters]]
- Next: [[09 - Gaussian normal distribution]]
