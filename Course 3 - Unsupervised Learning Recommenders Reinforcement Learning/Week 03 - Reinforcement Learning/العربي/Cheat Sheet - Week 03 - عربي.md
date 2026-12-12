# Cheat Sheet - Week 03: Reinforcement Learning

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning (Andrew Ng, Coursera)

## الفكرة الأساسية

الـ agent بياخد action $a$ في state $s$، بياخد reward $R(s)$، وبيتنقل لـ state جديدة $s'$، وبيكرر. مفيش dataset فيها الإجابات الصح — الخوارزمية لازم تكتشف بالتجربة والغلط أنهي actions بتجيب reward إجمالي عالي. الـ rewards ممكن تبقى موجبة أو سالبة، وغالباً بتيجي بعد الـ actions اللي سببتها بكتير (مشكلة الـ credit assignment).

المثال اللي ماشي معانا (Mars rover): 6 states في خط، actions شمال/يمين، والـ rewards $R = [100, 0, 0, 0, 0, 40]$. الـ states 1 و6 terminal — الوصول لواحدة فيهم بيخلص الـ episode. خد بالك من الاتفاق: الـ reward بتاعة الـ state اللي انت فيها، $R(s)$.

## الـ Return والـ discount factor

الـ return هو مجموع الـ rewards اللي جاية بعد خصمها:

$$G = R_1 + \gamma R_2 + \gamma^2 R_3 + \gamma^3 R_4 + \dots$$

الـ $\gamma$ (gamma) أو discount factor رقم أقل من 1 بشوية (0.9 أو 0.99 أو 0.999 في العملي؛ 0.5 في أمثلة الـ rover عشان الأرقام تبقى سهلة). الـ reward اللي بعد $t$ خطوة بتتضرب في $\gamma^t$، فالخوارزمية بتبقى مستعجلة: بتفضل الـ reward الأقرب، ولو الـ rewards سالبة بتفضل تأجلها على قد ما تقدر.

تحقق من الـ rover ($\gamma = 0.5$): من state 4 وانت رايح شمال على طول، الـ return $= 0 + 0.5(0) + 0.5^2(0) + 0.5^3(100) = 12.5$. لو رحت يمين: $0 + 0.5(0) + 0.5^2(40) = 10$. الشمال يكسب رغم إن الـ 100 أبعد.

## الـ Policy والـ Q function

الـ policy $\pi$ بتربط كل state بـ action: $\pi(s) = a$. الهدف policy تعظّم الـ return.

الـ state-action value function $Q(s, a)$ هي الـ return اللي هتاخده لو بدأت في state $s$، عملت action $a$ مرة واحدة، وبعدين اتصرفت بأحسن طريقة بعد كده. أول ما تعرف $Q$، الـ optimal policy بتبقى سهلة: في كل state اختار $a = \arg\max_a Q(s, a)$.

## معادلة Bellman

$$Q(s, a) = R(s) + \gamma \max_{a'} Q(s', a')$$

حيث $s'$ هي الـ state اللي بتوصلها بعد ما تعمل action $a$ في state $s$. لو $s$ terminal يبقى $Q(s, a) = R(s)$ (مفيش مستقبل). المعادلة دي هي الأساس كله: قيمة الـ action هي الـ reward دلوقتي زائد قيمة التصرف الأمثل من الـ state اللي بعدها بعد الخصم.

في بيئة stochastic (عشوائية)، نفس الـ action ممكن يوديك لـ states مختلفة، فالـ return بيبقى expected return (متوسط) على العشوائية، ومعادلة Bellman بتاخد متوسط على قيم $s'$ الممكنة.

## Continuous state spaces والـ deep RL

لما الـ state تبقى vector أرقام حقيقية (مكان وسرعة وزوايا هليكوبتر، قراءات حساسات مصنع، الـ lunar lander: $x, y, \dot{x}, \dot{y}, \theta, \dot{\theta}$ + ملامسة الرجلين = 8 أرقام و4 actions)، مش هتقدر تعمل جدول $Q$ لكل state. بدل كده درّب neural network $Q(s, a; W)$ — دي الـ Deep Q-Network (DQN). فيه معماريتين: تدخل $(s, a)$ وتطلع قيمة Q واحدة، أو تدخل $s$ بس وتطلع Q لكل الـ actions مرة واحدة (المعمارية المحسّنة، أسرع لأن forward pass واحدة بتدي كل الـ actions).

## تدريب الـ DQN

كرر على طول:

1. خد actions في البيئة (epsilon-greedy، تحت)، وخزّن tuples $(s, a, R(s), s')$.
2. اسحب tuples وابني أمثلة تدريب supervised: الـ input $x = (s, a)$، والـ target
$$y = R(s) + \gamma \max_{a'} Q(s', a') \qquad \text{(terminal: } y = R(s)\text{)}$$
3. درّب الشبكة على $(x, y)$ بـ mean squared error loss، زي supervised learning عادي.

الـ target $y$ بيتحسب بتوقعات الشبكة الحالية نفسها، وعشان كده التحسينات اللي تحت مهمة للاستقرار.

## التحسينات

- **Epsilon-greedy policy**: باحتمال $1 - \epsilon$ خد الـ greedy action $\arg\max_a Q(s, a)$ (exploit)، وباحتمال $\epsilon$ خد action عشوائي (explore). قيمة معتادة $\epsilon = 0.05$؛ وغالباً بتبدأ $\epsilon = 1.0$ (كله عشوائي) وتنقصها أثناء التدريب. الجشع الكامل ممكن يعلق في action متوسط للأبد لأنه عمره ما بيجرب البدائل.
- **Mini-batch**: درّب على batches صغيرة عشوائية من الـ tuples المخزنة بدل مثال واحد كل مرة — أسرع (vectorization) وتحديثات أقل ارتباطاً ببعض.
- **Soft updates**: خلي شبكة target منفصلة بأوزان $W^-$ بتستخدم بس في حساب $y$، وحرّكها ببطء ناحية أوزان الشبكة الأساسية: $W^- \leftarrow \tau W + (1 - \tau) W^-$ بـ $\tau$ صغيرة (مثلاً 0.01). ده بيمنع الـ target إنه يطارد نفسه.

## أرقام الـ lunar lander

الـ state: 8 أرقام. الـ actions: ما تعملش حاجة، شغّل المحرك الشمال / الرئيسي / اليمين. الـ rewards: crash $-100$، هبوط ناعم $+100$، الهبوط على الـ pad من $+100$ لـ $+140$ حسب المكان، rewards صغيرة موجبة/سالبة على القرب/البعد من الـ pad، وخصومات صغيرة على تشغيل المحركات. $\gamma = 0.98$.

## فحص الكود (week03_code.py)

الـ Mars rover، Q بالضبط بالـ value iteration. عند $\gamma = 0.5$: أحسن actions هي شمال، شمال، شمال، يمين للـ states 2-5، و$Q(4, \text{left}) = 12.50$ (زي الفيديو). عند $\gamma = 0.9$: شمال في كل حتة، $Q(5, \text{left}) = 65.61$ مقابل $Q(5, \text{right}) = 36.00$ (زي الفيديو). عند $\gamma = 0.3$: مستعجل زيادة — من state 4 بيروح يمين عشان الـ 40 الأقرب ($Q = 3.60$ مقابل $2.70$). والـ tabular Q-learning بالـ epsilon-greedy (epsilon بتنقص من 1.0 لـ 0.05، 20,000 episode، $\gamma = 0.5$) بيسترجع جدول Q بالضبط، أقصى خطأ 0.000.
