# Fairness bias and ethics

Course: Advanced Learning Algorithms — Week 03: Advice for Applying Machine Learning
Video 15 of 17 (7 min) — Arabic version: [[15 - Fairness bias and ethics - عربي]]

## Why this matters

ML systems now affect billions of people, so if yours affects people, it should be reasonably fair, reasonably free of bias, and built ethically. There are well-known failures: a hiring tool that discriminated against women (the company stopped using it, but it should never have been rolled out), face recognition systems that matched dark-skinned people to criminal mug shots far more often than lighter-skinned people, and bank loan systems biased against certain subgroups. Algorithms can also quietly reinforce negative stereotypes — for example, if a young girl searches for professions and never sees anyone who looks like her, that could discourage her from those careers.

There are also deliberately harmful uses: deepfake videos made without consent or disclosure (unlike the widely shared BuzzFeed Obama deepfake, which was released with full transparency), social media optimizing for engagement in ways that spread toxic or incendiary speech, bots generating fake comments for commercial or political purposes, and ML used for fraud and spam. The plain advice: don't build systems that harm society, and if you're asked to work on something unethical, walk away — even a project that would make money can be worth killing on ethical grounds.

## No simple checklist

Ethics is a huge subject that people have studied for thousands of years, and there is no checklist of five things that guarantees your work is ethical. Instead, here are practical suggestions that help:

- Assemble a diverse team to brainstorm what could go wrong, especially harm to vulnerable groups. Diversity across gender, ethnicity, culture and more makes the team better at spotting problems before rollout.
- Search the literature for standards or guidelines in your industry or application area — for example, emerging standards for what counts as a reasonably fair loan-approval system.
- Audit the system against the possible harms you identified, before deployment. If the worry is bias against certain genders or ethnicities, measure performance on those subgroups and fix problems first. This audit, between training and deploying, is a key line of defense.
- Develop a mitigation plan in case something goes wrong anyway — one simple plan is rolling back to an earlier system known to be reasonably fair. Self-driving car teams, for instance, had plans ready for accidents before ever putting cars on the road, instead of scrambling afterwards.
- Keep monitoring for harm after deployment, so you can trigger the mitigation plan quickly.

Not every project carries the same weight: a network deciding how long to roast coffee beans has far smaller ethical stakes than one deciding bank loans. But the habit of spotting problems and fixing them before they cause harm is worth building into every project.

## Try it yourself

1. You're about to deploy a loan-approval model. Name two things from this video you'd do before deployment, and one you'd keep doing after.
2. Why doesn't a five-item checklist solve the ethics question?

## Links

- Previous: [[14 - Full cycle of a machine learning project]]
- Next: [[16 - Error metrics for skewed datasets]]
