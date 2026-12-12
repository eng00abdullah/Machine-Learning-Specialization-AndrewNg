# Ethical use of recommender systems

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 11 of 15 (11 min) — Arabic version: [[11 - Ethical use of recommender systems - عربي]]

Recommender systems can make a lot of money, but some uses of them have left people and society worse off. This video is about thinking through that side before building one: what goal you set for the system, and what that goal quietly pushes it to do.

## The goal you choose matters

With binary labels, $y$ might mean the user clicked, engaged, or explicitly liked an item. But the bigger design choice is what the system is trying to maximize. A few common options:

- Recommend movies the user is most likely to rate five stars. That seems fine — showing people movies they will probably enjoy.
- Recommend products the user is most likely to buy. Also reasonable on the surface.
- Show ads most likely to be clicked. In practice many companies go further and favor ads that are likely to be clicked *and* where the advertiser bid a lot per click, since revenue depends on both.
- Recommend products that bring the company the largest profit. Plenty of shopping sites rank search results this way: a product they can buy cheaply and sell at a higher price gets pushed up, even if it is not the most relevant one for you.
- Show content that maximizes watch time or engagement. Sites that earn from ads have an incentive to keep you there longer so they can show you more ads.

The first two look harmless. The last three might be fine too, but they are where the problems tend to show up.

## Advertising can amplify good and bad businesses

Advertising acts like an amplifier, and it amplifies whatever business can pay the most for users.

Good example: travel. A travel company that gives people genuinely good trips tends to become more profitable, so it can bid higher for ads, get shown more often, and win more customers. Serving users well leads to more profit, which leads to more traffic — a virtuous cycle that helps good companies grow.

Bad example: payday loans, which charge extremely high interest, often to low-income people. In that business, one way to be profitable is to squeeze customers as hard as possible. The most exploitative lender earns the most, so it can bid the highest for ads, gets sent the most traffic, and can then exploit even more people. The same feedback loop now works in the harmful direction.

There is no easy fix. One idea is refusing ads from exploitative businesses, but even defining "exploitative" is hard. The point is to ask these questions openly, get several perspectives, and make design choices that do more good than harm.

## Maximizing engagement can amplify harmful content

It has been widely reported that optimizing for engagement — time spent watching videos or scrolling social media — has led big platforms to amplify conspiracy theories, hate, and toxicity, simply because that kind of content holds attention. The system is doing exactly what it was told to do; the goal itself is the problem.

A partial remedy is filtering out problematic content such as hate speech, fraud, scams, and some violent content. But again, deciding exactly what counts is surprisingly tricky, and companies, individuals, and even governments are still wrestling with it.

## Be transparent about the criteria

Most users assume an app is recommending things they will like. Many do not realize the app may really be maximizing its own profit rather than their enjoyment. If you can, be transparent about the criteria behind your recommendations. It is not always easy, but honesty about why something is being shown builds trust and tends to make the system do more good.

The takeaway: recommender systems are powerful and profitable, and that is exactly why the possible harm deserves thought alongside the benefit. Invite diverse perspectives, discuss, and only build things you believe leave people better off.

## Try it yourself

1. A video site changes its goal from "videos users rate highly" to "maximum watch time." What kinds of content might start getting recommended more, and why?
2. Why does the same advertising feedback loop help good travel companies but hurt people in the payday loan example?

## Links

- Previous: [[10 - Recommending from a large catalogue]]
- Next: [[12 - TensorFlow implementation of content-based filtering]]
