# Algorithm refinement epsilon-greedy policy

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 3: Reinforcement Learning
الفيديو 14 من 18 (9 دقايق) — النسخة الإنجليزي: [[14 - Algorithm refinement epsilon-greedy policy]]

## التصرف وانت لسه بتتعلم

حلقة التدريب فيها خطوة الـ lander بياخد فيها actions فعلاً وبيجمع خبرة. في الأول تقديرنا لـ $Q(s,a)$ بيكون ضعيف — لو كان كويس أصلاً، كان التعلم خلص. ففيه سؤال حقيقي هنا: تختار الـ actions إزاي والحاجة اللي بتوجه الاختيارات دي لسه مش موثوقة؟

الاختيار العشوائي تماماً طرف من الأطراف، وغالباً هيختار actions وحشة. الاختيار الطبيعي التاني، سمّيه option 1، هو إنك تثق دايماً في التقدير الحالي وتختار الـ action صاحب أكبر $Q(s,a)$، يعني تعمل أحسن ما تقدر باللي انت معتقدُه دلوقتي. ده بيشتغل بشكل معقول، بس ليه طريقة فشل تستاهل تتفهم.

## ليه الـ greedy دايماً ممكن يتحبس

افترض إن parameters الشبكة اتهيأت بالصدفة بحيث $Q(s,\text{main})$ تطلع قليلة جداً في كل state — الـ algorithm بيبدأ معتقد إن تشغيل الـ main thruster عمره ما يستاهل. تحت option 1 عمره ما هيشغّل الـ main thruster، لأن دايماً فيه action تاني شكله أحسن. ولأنه عمره ما بيجرّبه، عمره ما بيجمع الخبرة اللي هتوريه إن الـ main thruster أوقات هو بالظبط اللي محتاجُه. حكم مسبق عشوائي في البداية بيبقى دائم، بس عشان الـ policy عمرها ما اختبرته.

## قاعدة epsilon-greedy

Option 2 بيصلح ده بإنه يمشي ورا التقدير أغلب الوقت، بس أوقات يتصرف عشوائياً. لو $\varepsilon = 0.05$ مثلاً، الـ lander بيختار الـ action اللي بيكبّر $Q(s,a)$ باحتمال $0.95$، وبيختار action عشوائي باحتمال $0.05$:

$$a = \begin{cases} \arg\max_a Q(s,a) & \text{with probability } 1-\varepsilon \\ \text{a random action} & \text{with probability } \varepsilon \end{cases}$$

الحركات العشوائية اللي بتحصل أوقات دي معناها إن كل action بيضل يتجرّب في states مختلفة، فالشبكة تقدر تصلح مفاهيمها الغلط في الأول بدل ما تتحبس فيها. دي الـ epsilon-greedy policy، وهي الطريقة القياسية لاختيار الـ actions أثناء التعلم.

الاسم فعلاً ملخبط: لو $\varepsilon = 0.05$ انت greedy 95% من الوقت، مش 5%. اسم زي "$(1-\varepsilon)$-greedy" كان هيوصفها أحسن، بس الاسم التاريخي ثبت، و$\varepsilon$ بتشير لنسبة الوقت اللي بتقضيه في الـ exploration.

## Exploration ضد exploitation

الخطوات العشوائية اسمها exploration: تجربة حاجة ممكن ما تبانش الأحسن عشان تتعلم عنها أكتر. وأخذ الـ action صاحب أعلى $Q(s,a)$ اسمه greedy action، أو exploitation — استخدام اللي اتعلمته لحد دلوقتي عشان تجيب أحسن return تقدر عليه. (كلمة exploitation هنا مجرد مصطلح قديم في الـ reinforcement learning معناه الاستفادة من معرفتك.) الموازنة بين التجربة أوقات قد إيه والاستفادة أوقات قد إيه هي الـ exploration–exploitation trade-off، وepsilon-greedy أبسط طريقة لعمل التوازن ده.

حيلة شائعة هي تغيير $\varepsilon$ مع الوقت: تبدأ عالية وتنقص تدريجياً. في تمرين الـ lunar lander ممكن تبدأ بـ $\varepsilon = 1.0$، تتصرف عشوائي تماماً طول ما التقديرات ما ليهاش معنى، وتنزّلها لحد حوالي $0.01$، ففي الآخر الـ lander يتصرف greedy 99% من الوقت ونادراً ما يعمل حاجة عشوائية. كود الـ lab بيوري طريقة لجدولة النقصان ده.

الرسم اللي تحت بيوضح إزاي epsilon عادة بتنقص أثناء التدريب، وبتحوّل التوازن من الـ exploration في الأول للـ exploitation بعدين.

![](../Charts/chart-epsilon-greedy.png)

## تحذير عن الـ hyperparameters

بالتصميم المحسّن وepsilon-greedy policy، الـ algorithm بيشتغل كويس بشكل معقول على الـ lunar lander أصلاً. بس الـ reinforcement learning حساس للـ hyperparameters بشكل ملحوظ أكتر من الـ supervised learning. في الـ supervised learning، learning rate صغير شوية ممكن يخلي التدريب ياخد تلات أضعاف الوقت — مزعج بس مش قاتل. في الـ reinforcement learning، اختيار $\varepsilon$ أو parameter تاني بشكل وحش ممكن يخلي التعلم ياخد عشر أو مية ضعف الوقت. الـ algorithms دي ببساطة أقل نضجاً، وضبطها ممكن يكون محبط فعلاً. الـ practice lab بيديك قيم parameters معقولة عشان تشغّل الـ lander من غير وجع كتير.

الفيديو الجاي اختياري: بيغطي تحسينين كمان، mini-batches وsoft updates، بيخلوا الـ algorithm أسرع وأوثق.

## جرّب بنفسك

1. لو $\varepsilon = 0.05$ والـ lander خد 200 action، تتوقع حوالي كام واحد منهم يكون خطوات exploration عشوائية؟
2. اشرح بكلماتك إزاي policy greedy دايماً ممكن تتجنب نهائياً action هو فعلاً كويس، وإزاي epsilon-greedy بتمنع ده.

## لينكات

- اللي قبله: [[13 - Algorithm refinement Improved neural network architecture - عربي]]
- اللي بعده: [[15 - Algorithm refinement Mini-batch and soft updates - عربي]]
