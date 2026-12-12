# Andrew Ng and Chelsea Finn on AI and Robotics

Course: Unsupervised Learning, Recommenders, Reinforcement Learning — Week 03: Reinforcement Learning
Video 18 of 18 (interview) — Arabic version: [[18 - Andrew Ng and Chelsea Finn on AI and Robotics - عربي]]

A conversation at Stanford with Professor Chelsea Finn, who works in computer science and electrical engineering and leads a lab applying machine learning, especially reinforcement learning, to robotics.

## Choosing computer science

Finn considered directions from biology to aerospace. Computer science at MIT attracted her for its flexibility: with software you can build many things, and the same skills could later lead into biology, robotics or elsewhere. Ng links this to software eating the world and AI now eating software; Finn agrees machine learning opens many doors, in robotics, language, biology and other fields.

## What robot demos do and do not show

Videos of humanoid robots doing backflips or parkour, like Boston Dynamics demos, are astonishing, and it is easy to anthropomorphize: a person who could do that could probably do much else. But the robot was set up and tuned for that particular environment; change the environment, setup or task and it often falls flat. Robots are useful today in controlled settings like factories. The hard problem is generality across many objects, environments and scenarios, with human-like flexibility.

## Diverse data, simulation, and its limits

Other areas of machine learning succeeded by training on huge, broad datasets, like all of Wikipedia. Finn wants something similar for robotics, but there is no "Wikipedia for robot motor control" — no internet data on how to move robot fingers to tie shoes. Robots can in principle collect their own diverse data, but making it useful and diverse is the challenge. Her lab combines robots collecting data in many environments, human demonstrations, and internet videos of humans, hoping robots generalize beyond one lab scenario.

Simulation, like video games, offers lots of data, but its physics differs from reality: friction on a table, or in the grooves of a bottle cap being screwed closed, is hard to model. A policy trained in simulation may fail in the real world because of such errors, so simulation is promising but should not be the only bet; real data matters too.

## Homes, kitchens, and meta-learning

Factories suit robots because they are controlled; homes and kitchens are among the least controlled environments. Finn wants robots useful in any home or office, which means collecting data there, not only in labs; her group is putting robots into real homes to see their diversity.

How many kitchens must a robot see before handling a new one? For pressing a microwave button, perhaps 20 to 100 kitchens. Making cereal looks simple for people but has many steps for a robot — liquids, cereal, fridge — and might need thousands of kitchens; even tens of thousands might not fully solve it, as autonomous driving shows. Robots must also adapt on the fly.

That is meta-learning, a major part of Finn's PhD. In a new kitchen with a slightly different pantry door, a robot may need trial and error on that door, but learning from scratch at test time on tiny data works poorly. Meta-learning uses past kitchens and tasks to optimize the ability to learn new things quickly — in the simplest case tuning a learning rate, in richer versions optimizing the whole learning algorithm. Her thesis put a learning problem inside another, a bilevel optimization, so inner learning becomes faster and more efficient.

## Inside a robotics lab

Lab work resembles other machine learning: code, train, evaluate. The extra part is the real robot — control stack, cameras, data collection sometimes via a VR controller, then watching the model act in real life, which Finn finds more rewarding than an accuracy number. It takes persistence: motors break, cameras return zeros, and there are more possible bugs than in pure software. Debugging means ruling out error sources, deciding software versus hardware, and inspecting your data — the images the robot sees, learned features, or replaying actions to check a motion reproduces on another robot.

## Reinforcement learning on real robots

Reinforcement learning appeals because a robot could learn alone by trial and error. In practice, first, it usually assumes a reward: a game score in Pong or Atari. The real world gives no score, so the robot may need to learn what success means while learning how to achieve it. Showing examples or full demonstrations and using inverse reinforcement learning can infer the underlying reward. Second, trial and error needs resetting to a starting point; learning a backflip means standing up after falling. Learning recovery behaviour, and its interplay with learning the task, is itself hard; automating it avoids people lugging the robot back each attempt.

## End-to-end learning and bigger shared datasets

Finn was early in end-to-end reinforcement learning for robotics. As deep learning rose after AlexNet, earlier robotics was largely "blind", without cameras; she wanted one network mapping camera images directly to joint torques. Eventually a single network learned screwing a cap on a bottle and putting a coat hanger on a rack, pixels to torques. The paper was rejected twice — roboticists distrusted black-box networks — then published, and policy networks from camera images are now a prominent paradigm. She expects growth, though control theory remains useful in controlled settings.

Looking ahead, she wants broader datasets. Robot learning still collects a small dataset per lab project; if vision researchers had to collect ImageNet for every project, progress would be slow. She predicts reused, larger datasets shared across institutions and platforms. Start by standardizing roughly one platform and setup, collect diverse data, then gradually relax standardization — different control stacks, versions, grippers, eventually many robots and environments.

Reinforcement learning also applies beyond robots, as a general method for decisions with delayed rewards: her group used it and meta-reinforcement learning in education, playing students' Breakout programs to find bugs and give feedback.

## Advice and resources

Her advice: get your feet wet and build something; learning toward a goal is one of the best ways to learn. Simulated robots are easiest to start with, but early hardware teaches how hard robotics is and makes success rewarding. Cheaper robots exist, or build one from wheels, a camera or a smartphone; Finn started with LEGO robotics in middle school, as did Ng in competitions. Resources include online reinforcement learning courses and videos, Sutton and Barto's textbook, tutorials and codebases, a free physics engine such as MuJoCo, and ROS, the Robot Operating System used to interface with robots — which Ng notes came from his lab's work with Willow Garage. Entry paths keep growing, making this an exciting time to join the field.

## Try it yourself

1. Think of an impressive robot video you have seen. What small change to the environment would you test to check whether the robot truly generalizes?
2. If you wanted to start in robotics this month, would you begin in simulation or with cheap hardware like LEGO, and what small thing would you build first?

## Links

- Previous: [[17 - Summary and thank you]]
