# Unsupervised learning part 1

Course: Supervised Machine Learning: Regression and Classification — Week 01: Introduction to Machine Learning
Video 6 of 20 (8 min) — Arabic version: [[06 - Unsupervised learning part 1 - عربي]]

## No labels: find the structure yourself

In unsupervised learning the data comes with inputs x but **no output labels y**. Nobody gives the right answers. The job is to find some structure or pattern in the data on your own — that is why it is called unsupervised.

Take the tumor data without the benign/malignant labels. An unsupervised algorithm might decide the points form two groups, two **clusters**. Grouping unlabeled data into clusters is called a **clustering algorithm**.

Two groups hiding in unlabeled data — clustering finds them:

![](../Charts/chart-clustering.png)

## Clustering in the real world

- **Google News**: every day it reads hundreds of thousands of articles and groups related stories. In Ng's example, five articles about a giant panda giving birth to twin cubs at a Japanese zoo cluster together because they share words like "panda", "twin", and "zoo". Nobody at Google tells the algorithm which words matter — the topics change daily, so the algorithm figures out today's clusters by itself.
- **DNA microarray data**: each column is one person's gene activity, each row a gene; colors show how active each gene is in each person. Clustering groups people into types (type 1, type 2, type 3) without anyone defining those types in advance.
- **Market segmentation**: companies cluster huge customer databases into segments to serve each group better. DeepLearning.AI clustered its own community and found groups motivated by growing their skills, developing their career, or staying updated on AI.

## Try it yourself

1. What exactly is missing from the data in unsupervised learning, compared to supervised?
2. Why can't Google News just have employees group the articles by topic every day?

## Links

- Previous: [[05 - Supervised learning part 2]]
- Next: [[07 - Unsupervised learning part 2]]
