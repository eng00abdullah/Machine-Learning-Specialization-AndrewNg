# Andrew Ng and Chris Manning on Natural Language Processing

Course: Advanced Learning Algorithms — Week 04: Decision Trees
Video 14 of 14 (interview) — Arabic version: [[14 - Andrew Ng and Chris Manning on Natural Language Processing - عربي]]

An interview with Chris Manning, professor of computer science and linguistics at Stanford, director of the Stanford AI Lab, and the most highly cited researcher in NLP. No new algorithms here — it is a career and field overview.

## From linguistics to NLP

Manning started interested in human language itself: how children acquire it, how adults understand each other. As an undergrad in Australia he did majors in math, computer science, and linguistics (Ng, it turns out, was also a triple major: statistics and economics among them). His PhD was in linguistics, studying syntax. In the early 1990s NLP was mostly hand-built rule-based systems, but digital text and speech were becoming available — legal materials, newspapers, parliamentary records, millions of words — and it was clear empirical, statistical methods were the way forward. Fun detail: his undergrad honors thesis, learning English verb past-tense forms, used the C4.5 decision tree algorithm.

## What NLP is

Natural language processing (also called computational linguistics) is doing anything intelligent with human languages: understanding it, producing it, acquiring it. Applications include machine translation, question answering, summarization, and search. Web search is arguably the biggest NLP application, and it has moved from keyword matching to real question answering. Site search on shopping and movie websites is also increasingly sophisticated NLP.

## Three eras

1. **Rule-based** (before the 1990s): hand-written rules, e.g. an English sentence is subject noun phrase + verb + object noun phrase; disambiguate "star" by context.
2. **Statistical NLP** (mid-1990s to about 2010): compute statistics over large text collections, build ML models. Manning was a leader of this shift.
3. **Deep learning** (from about 2010): neural networks for parsing, sentiment analysis, question answering — at first, the same tasks with a better model instead of logistic regression or SVMs. Ng, in the office next door at Stanford, was an early evangelist who got Manning into neural networks.

## Word vectors, then large language models

The GloVe word vectors were a precursor: learn a vector per word by predicting words from context over massive text, and the vectors capture meaning — analogies like pencil is to drawing as paintbrush is to painting. The bigger break came around 2018, combining the **transformer** architecture (2017, scalable on parallel GPUs) with self-supervised next-word prediction on huge text: BERT, GPT, and successors. Predicting the next word well forces a model to learn sentence structure, meaning, and even world knowledge — to complete "the currency used in Fiji is...", it needs facts. Manning calls this close to an "AI-complete" task, though not fully: some human abilities, like mathematical insight or 3D physical reasoning, are not language problems, even if language describes much of the world.

## Fine-tuning, prompting, and what comes next

First you pre-train a large language model by next-word prediction, billions of times. Then, for a specific task: traditionally fine-tune on labeled data — and the pre-trained knowledge means 100 labeled examples can now beat what 50,000 gave in the old world. More recently, **prompting**: just instruct the model in natural language, with examples or explicit instructions, and it does the task. Manning finds this mind-blowing even after 30 years in NLP. On prompt engineering, he thinks it is both the future and currently a hack: today wording tweaks matter a lot, unlike talking to humans, but that should fade. The lasting change is human language becoming an instruction language for computers, replacing menus and code for many tasks.

On rules vs data: learning from data is clearly the way forward, and he does not expect hand-coded linguistic rules to return. But structure and inductive bias still matter — transformers are association machines trained on tens of billions of words, far more data than a child hears (a child is exposed to more than the 30 million words of his early statistical work, yet learns far more efficiently). Interestingly, transformers seem to discover linguistic structure themselves, like English subject-verb-object order versus Japanese verb-final order.

## Advice for entering the field

- It is a great time: software is being reinvented around ML, with opportunities everywhere.
- Get foundations: core ML methods, losses, training, diagnosing errors. Know transformers — they are spreading to vision, bioinformatics, robotics.
- For NLP specifically, some sensitivity to human language helps, even though you will not encode rules by hand.
- You do not need a CS degree to start: libraries are good enough that high school students build models. But for depth, mathematics — especially calculus, since deep learning optimizes functions — eventually matters. Manning learned calculus-adjacent skills along the way; a psychologist friend of his took calculus in grad school. It is not too late.
- Automatic differentiation means nobody derives gradients by hand anymore (2010–2015, people did). Abstractions remove the need for calculus to build models, but understanding helps when things break — like knowing how sort works when a library sort misbehaves.

## Try it yourself

1. What changed around 2018 that Manning sees as a bigger break than the 2010 deep learning shift?
2. Why does next-word prediction force a model to learn more than word statistics? Give the Fiji example in your answer.

## Links

- Previous: [[13 - When to use decision trees]]
