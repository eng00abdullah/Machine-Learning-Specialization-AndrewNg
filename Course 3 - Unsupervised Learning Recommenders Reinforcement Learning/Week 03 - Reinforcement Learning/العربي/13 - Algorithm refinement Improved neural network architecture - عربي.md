# Algorithm refinement Improved neural network architecture

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 3: Reinforcement Learning
الفيديو 13 من 18 (3 دقايق) — النسخة الإنجليزي: [[13 - Algorithm refinement Improved neural network architecture]]

## المشكلة في التصميم الأول

في الفيديو اللي فات الشبكة كانت بتاخد الـ state وaction واحد كـ input وبتطلع رقم واحد هو $Q(s,a)$. في الـ lunar lander ده كان معناه 12 رقم input. المشكلة عملية: في أي state فيه أربعة actions ممكنة، فعشان تعرف أنهي واحد شكله الأحسن لازم تشغّل الشبكة أربع مرات منفصلة، مرة لكل action، وبعدين تقارن الأربع إجابات. إنك تعمل كده في كل state ده إهدار.

أغلب تطبيقات DQN (Deep Q-Network) الحقيقية بتتجنب ده بتغيير شكل الشبكة، وده التحسين الصغير اللي في الفيديو ده.

## شبكة واحدة، والأربع قيم Q مرة واحدة

التصميم المحسّن بيدخّل الـ state بس: 8 أرقام بيوصفوا الـ lander. الـ state بيعدي على طبقتين hidden كل واحدة 64 unit، وطبقة الـ output بقى فيها أربعة units بدل واحد. الأربع outputs دول المفروض يكونوا بالترتيب $Q(s,\text{nothing})$ و$Q(s,\text{left})$ و$Q(s,\text{main})$ و$Q(s,\text{right})$.

فـ forward pass واحدة بتديك القيمة المتوقعة لكل action في الـ state دي:

$$Q(s,\cdot) = \big[\,Q(s,\text{nothing}),\; Q(s,\text{left}),\; Q(s,\text{main}),\; Q(s,\text{right})\,\big]$$

واختيار أحسن action بيبقى مجرد إنك تاخد أكبر رقم من الأربعة. inference واحدة بدل أربعة، كل مرة.

## وده كمان بيسرّع هدف Bellman

نفس التوفير بيظهر جوه التدريب. معادلة Bellman محتاجة الحد $\max_{a'} Q(s',a')$ للـ state اللي بعدها $s'$، مضروب في $\gamma$ ومتزود على الـ reward. بالتصميم الجديد بتشغّل الشبكة مرة واحدة على $s'$، وتاخد الأربع قيم $Q(s',a')$ مع بعض، وتاخد أكبرهم عشان تبني الهدف للطرف اليمين من المعادلة.

قاعدة التعلم نفسها ما اتغيرتش؛ الشبكة بس مترتبة بحيث الكميات اللي بنطلبها على طول تطلع مرة واحدة. وده التصميم المستخدم في الـ practice lab.

التحسين اللي جاي عن السلوك مش عن التصميم: طول ما التقديرات لسه ضعيفة، الـ lander يختار الـ actions بتاعته إزاي؟ دي الـ epsilon-greedy policy في الفيديو الجاي.

## جرّب بنفسك

1. بالتصميم القديم، محتاج كام forward pass عشان تختار action في state واحدة من الـ lunar lander، وكام بالتصميم الجديد؟
2. لو المشكلة فيها 6 actions ممكنة بدل 4، إيه اللي هيتغير في الشبكة الجديدة، وإيه اللي هيفضل زي ما هو؟

## لينكات

- اللي قبله: [[12 - Learning the state-value function - عربي]]
- اللي بعده: [[14 - Algorithm refinement epsilon-greedy policy - عربي]]
