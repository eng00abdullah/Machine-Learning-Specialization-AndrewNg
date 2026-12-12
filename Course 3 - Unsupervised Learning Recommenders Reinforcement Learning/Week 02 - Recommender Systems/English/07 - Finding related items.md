# Finding related items

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 7 of 15 (7 min) — Arabic version: [[07 - Finding related items - عربي]]

When you look at a book or a movie on a shopping or streaming site, it often shows you other items similar to the one you are viewing. Collaborative filtering gives a natural way to do that, using the features it already learned.

## Similar items = nearby feature vectors

Collaborative filtering learns a feature vector $x^{(i)}$ for every item $i$. Early in the week we used a made-up example where the features meant things like "how much of a romance movie" versus "how much of an action movie". In practice, when the algorithm learns $x^{(i)}$ on its own, the individual features $x_1, x_2, x_3, \dots$ are usually hard to interpret — you cannot cleanly say $x_1$ is action and $x_2$ is foreign film. But taken together, the whole vector still says something real about what the item is like.

So to find items related to item $i$, look for an item $k$ whose feature vector $x^{(k)}$ is close to $x^{(i)}$. Closeness is measured by the squared distance:

$$\sum_{l=1}^{n} \left( x_l^{(k)} - x_l^{(i)} \right)^2 = \left\| x^{(k)} - x^{(i)} \right\|^2$$

where $n$ is the number of features. Instead of taking only the single closest item, take the 5 or 10 items with the smallest distances, and those are your related items to show the user. Because the features capture what an item is about, items with similar features tend to genuinely be similar items.

The chart below shows item feature vectors as points, with the nearest neighbours of one item highlighted by their small distances to it.

![](../Charts/chart-related-items.png)

This idea of finding related items also turns out to be a useful building block later in the week for a more powerful recommender system.

## Two limitations of collaborative filtering

**Cold start.** Collaborative filtering struggles when something is new. If a movie has just been published and hardly anyone has rated it, how do you rank it? And for a new user who has rated only a few items, how do you show them something sensible? Mean normalization (previous video) helps a lot, but the basic problem remains: with very few ratings for an item or a user, the results for that item or user may not be very accurate. This is the cold start problem.

**Side information is hard to use.** Collaborative filtering has no natural way to use extra information you may have about items or users. For a movie you might know its genre, its stars, the studio, the budget, and more. For a user you might know demographics like age, gender, and location, or preferences they stated, such as liking some genres and not others. Even small cues can help: the user's IP address says a lot about their location, and whether they are on mobile or desktop, or which web browser they use, can be surprisingly correlated with their preferences — users of Chrome, Firefox, Safari, and Microsoft Edge actually behave in noticeably different ways, so with enough data even the browser is a hint about what someone might like.

Collaborative filtering is still a powerful family of algorithms, but these limitations motivate the next topic: content-based filtering, a state-of-the-art approach used in many commercial systems today, which can address a lot of them.

## Try it yourself

1. Item $i$ has features $x^{(i)} = (1, 0)$ and item $k$ has $x^{(k)} = (1.2, 0.1)$. What is $\|x^{(k)} - x^{(i)}\|^2$? If another item is at squared distance 0.5 from $i$, which one is more related to $i$?
2. A brand-new user signs up and rates one movie. Which of the two limitations does this fall under, and why does collaborative filtering struggle here?

## Links

- Previous: [[06 - TensorFlow implementation of collaborative filtering]]
- Next: [[08 - Collaborative filtering vs Content-based filtering]]
