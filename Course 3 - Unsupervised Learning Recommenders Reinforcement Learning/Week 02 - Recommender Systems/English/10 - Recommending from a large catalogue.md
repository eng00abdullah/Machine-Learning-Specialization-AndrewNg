# Recommending from a large catalogue

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 10 of 15 (8 min) — Arabic version: [[10 - Recommending from a large catalogue - عربي]]

Real recommender systems often have to pick a handful of items out of a huge catalogue. A large movie streaming site may have thousands of movies, an ad system may choose from millions of ads, a music site may have tens of millions of songs, and a large shopping site may have millions or tens of millions of products.

When a user shows up, you have their features $x_u$. But running neural network inference on thousands or millions of items, every time a user arrives, just to compute all the dot products and find the best few, is computationally infeasible. So large-scale recommender systems are usually built in two steps: **retrieval** and **ranking**.

## Step 1: Retrieval

Retrieval generates a large list of plausible candidates. It should cover a lot of things you might recommend, and it is fine if it includes plenty of items the user will not like. For movies, retrieval might combine sources like these:

- For each of the last 10 movies the user watched, take the 10 most similar movies. Since similar movies for a given movie can be pre-computed (last video), this is just a lookup table — no computation needed when the user arrives.
- For the user's most-watched genres — say they watch a lot of romance, comedy, and historical drama — add the top 10 movies in each of those three genres.
- Add the top 20 movies in the user's country.

This is all very quick, and you end up with maybe 100 or a few hundred plausible movies. The goal of retrieval is broad coverage: make sure the list contains many good options, even if it also contains some the user would not like at all.

Finally, merge everything retrieved into one list, removing duplicates and removing items the user has already watched or already purchased, which you probably do not want to recommend again.

## Step 2: Ranking

Ranking takes that retrieved list — maybe a few hundred movies — and ranks them with the learned model. For each user–movie pair, feed the user features and movie features into the network, compute the predicted rating, and then show the user the items with the highest predicted ratings first.

There is a useful optimization here: if you have pre-computed $v_m$ for all the movies in advance, then when a user arrives you only need to run the user network once to compute $v_u$, and after that ranking is just dot products $v_u \cdot v_m$ over the retrieved items, which is fast.

The chart below shows the funnel: a huge catalogue narrowed down by retrieval to a few hundred candidates, then ranked by the model to produce the final recommendations.

![](../Charts/chart-retrieval-ranking.png)

## How many items to retrieve?

One decision you have to make is how many items retrieval should pass to the more accurate ranking step. Retrieving more items tends to give better recommendations, but makes the system slower. To choose between retrieving, say, 100, 500, or 1000 items, run offline experiments: check whether retrieving 500 instead of 100 makes the model's predicted ratings (or estimated probabilities that $y^{(i,j)} = 1$) for the retrieved items much higher. If the extra items bring in much better candidates, that argues for retrieving more, even at some cost in speed.

With retrieval pruning away the vast majority of items that are not worth scoring carefully, and ranking making careful predictions on the rest, the system can be both fast and accurate even on very large catalogues.

One last thing before moving on: recommender systems are commercially important, but there are significant ethical issues around them too, and some have caused real harm. The next video looks at using them ethically, in a way that serves your users and society as well as yourself and your company.

## Try it yourself

1. A music site has tens of millions of songs. Why can it not simply run the ranking model on every song for each user who opens the app, and what does retrieval do instead?
2. Retrieval returns 100 candidates, but offline experiments show that retrieving 500 brings in items with much higher predicted ratings. What does that suggest, and what is the trade-off?

## Links

- Previous: [[09 - Deep learning for content-based filtering]]
- Next: [[11 - Ethical use of recommender systems]]
