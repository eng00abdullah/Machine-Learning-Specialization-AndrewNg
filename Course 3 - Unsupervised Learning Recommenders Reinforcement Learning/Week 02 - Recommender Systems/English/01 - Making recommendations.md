# Making recommendations

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 02: Recommender Systems
Video 1 of 15 (6 min) — Arabic version: [[01 - Making recommendations - عربي]]

## Why recommender systems matter

This week is about recommender systems. They get a fair amount of attention in research, but their practical and commercial impact is even bigger. Shopping sites suggest products, streaming sites suggest movies, food delivery apps suggest restaurants, and for many companies a large share of sales comes from these recommendations. So it is worth understanding how they work.

The running example for the week is predicting movie ratings. Imagine running a movie streaming site where users rate movies with stars. To keep the numbers simple, the ratings here go from 0 to 5 stars instead of 1 to 5.

## The example data

There are four users — Alice, Bob, Carol and Dave, numbered 1 to 4 — and five movies: Love at Last, Romance Forever, Cute Puppies of Love, Nonstop Car Chases and Swords vs Karate. Each user has rated some of the movies but not all of them. A question mark means the user has not watched that movie yet, so there is no rating.

| Movie | Alice (1) | Bob (2) | Carol (3) | Dave (4) |
|---|---|---|---|---|
| Love at Last | 5 | 5 | 0 | 0 |
| Romance Forever | 5 | ? | ? | 0 |
| Cute Puppies of Love | ? | 4 | 0 | ? |
| Nonstop Car Chases | 0 | 0 | 5 | 4 |
| Swords vs Karate | 0 | 0 | 5 | 0 |

The table below shows the same ratings as a matrix, with the missing entries marked.

![](../Charts/chart-ratings-matrix.png)

Alice and Bob clearly like the romance movies and dislike the action ones, while Carol is the opposite. Dave dislikes most of what he has seen except Nonstop Car Chases.

Movies are just the example. The same setup works for recommending products, restaurants, websites, or which articles to show someone on social media. In general there is a set of users and a set of items, and we want to suggest items to users.

## Notation

- $n_u$ = number of users. Here $n_u = 4$.
- $n_m$ = number of movies (more generally, number of items). Here $n_m = 5$.
- $r(i,j) = 1$ if user $j$ has rated movie $i$, and $r(i,j) = 0$ if they have not.
- $y^{(i,j)}$ = the rating user $j$ gave movie $i$ (only defined when $r(i,j) = 1$).

For example, Alice rated movie 1 but not movie 3, so $r(1,1) = 1$ and $r(3,1) = 0$. And Bob gave movie 3 a rating of 4, so $y^{(3,2)} = 4$.

The $r(i,j)$ indicator matters because not every user rates every movie, and the system needs to know which ratings actually exist and which are missing.

## The goal

The idea is to predict how a user would rate the movies they have not rated yet — the question marks in the table. If we can predict that Alice would give Cute Puppies of Love a high rating, we should recommend it to her. In general, we recommend the items a user is predicted to rate highly, close to 5 stars.

The next video starts building an algorithm for this, with one simplifying assumption for now: that we have extra information (features) about each movie, like how much of a romance or an action movie it is. Later in the week we drop that assumption and ask how to make recommendations without such features.

## Try it yourself

1. In the table above, what are $r(2,3)$ and $y^{(4,4)}$?
2. Which movie would you guess Alice would rate highest among the ones she has not seen, and why?

## Links

- Next: [[02 - Using per-item features]]
