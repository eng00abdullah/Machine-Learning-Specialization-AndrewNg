# Algorithm refinement Mini-batch and soft updates

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 3: Reinforcement Learning
الفيديو 15 من 18 (11 دقايق، اختياري) — النسخة الإنجليزي: [[15 - Algorithm refinement Mini-batch and soft updates]]

الفيديو الاختياري ده بيغطي آخر تحسينين. الـ mini-batches بتسرّع الـ algorithm (والفكرة مفيدة بنفس القدر في الـ supervised learning)، والـ soft updates بتساعده يوصل لحل بشكل أوثق. الـ algorithm بيشتغل من غيرهم، بس بيهم بيشتغل أحسن بشكل ملحوظ.

## Mini-batches، الأول في الـ supervised learning

عشان تشوف الفكرة، ارجع لمثال أسعار البيوت من الكورس الأول. الـ linear regression هناك كان ليه cost $J(w,b) = \frac{1}{2m}\sum (\hat{y} - y)^2$ على $m$ مثال تدريب، والـ gradient descent كان بيحدّث $w$ و$b$ مراراً باستخدام مشتقات الـ cost دي. وقتها $m$ كانت صغيرة جداً، حوالي 47 مثال.

دلوقتي تخيل $m = 100$ مليون بدل كده — تعداد سكاني وطني لوحدات السكن بحجم كده. كل خطوة gradient descent واحدة هتتطلب حساب متوسط على الـ 100 مليون مثال كلهم، وبعدين خطوة صغيرة واحدة، وبعدين مسح الـ dataset كلها تاني للخطوة اللي بعدها. ده بطيء جداً.

الـ mini-batch gradient descent بيتجنب استخدام كل حاجة مرة واحدة. اختار رقم أصغر، قول $m' = 1{,}000$، وفي كل iteration احسب الـ cost والـ gradient باستخدام subset من $m'$ مثال بس:

$$J(w,b) \approx \frac{1}{2m'} \sum_{\text{mini-batch}} \left(\hat{y} - y\right)^2$$

كل iteration دلوقتي بتبص على 1,000 مثال بدل 100 مليون، فكل خطوة أرخص بكتير. تقدر تمسح البيانات على دفعات، أو تختار subset عشوائية جديدة كل مرة.

ليه ده معقول؟ حتى خمس أمثلة بيوت بيمثلوا بشكل ما الخط اللي عايز توصله في الآخر، فخطوة تخلي النموذج يناسب الخمسة دول أحسن شوية هي خطوة معقولة. الـ iteration اللي بعدها بتستخدم خمسة تانيين، وهكذا. على خطوط الـ cost، الـ batch gradient descent بيتحرك بثقة ناحية الـ minimum في كل خطوة، بينما خطوات الـ mini-batch بتروح تقريباً في الاتجاه الصح بس بصخب — أوقات subset مش محظوظة تبعتك لحظياً في الاتجاه الغلط. بس في المتوسط، بتتحرك ناحية الـ minimum، ولأن كل iteration أرخص بكتير، الـ algorithm كله أسرع بكتير. للـ datasets الكبيرة في الـ supervised learning، نسخ الـ mini-batch (غالباً مع optimizers زي Adam) هي المعتاد مش الـ batch gradient descent الكامل.

## Mini-batches في algorithm الـ reinforcement learning

نفس الفكرة بتنطبق على الـ replay buffer. حتى لو مخزن أحدث 10,000 tuple من نوع $(s, a, R(s), s')$، مش لازم تدرّب على الـ 10,000 كلهم كل مرة. بدل كده، خد subset من، قول، 1,000 tuple، وابني منهم 1,000 مثال تدريب، ودرّب الشبكة على دول بس. كل جولة تدريب بتبقى أصخب شوية بس أسرع بكتير، وبشكل عام algorithm الـ reinforcement learning بيسرع.

## Soft updates

التحسين التاني بيخص خطوة "set $Q = Q_{\text{new}}$" في الـ algorithm. الخطوة دي بتنسخ الشبكة اللي اتدربت جديد فوق القديمة في قفزة مفاجئة واحدة. لو الشبكة الجديدة بالصدفة طلعت أسوأ شوية من القديمة، انت لسه مغطي دالة $Q$ بتاعتك بنسخة أسوأ وأصخب.

اكتب parameters الشبكة القديمة $W, B$ واللي اتدربت جديد $W_{\text{new}}, B_{\text{new}}$. الخطوة الأصلية بتخلي $W = W_{\text{new}}$ و$B = B_{\text{new}}$. الـ soft update بدل كده بيتحرك جزء صغير بس من الطريق:

$$W := 0.01\,W_{\text{new}} + 0.99\,W, \qquad B := 0.01\,B_{\text{new}} + 0.99\,B$$

بشكل عام، بمعدل صغير $\tau$ (هنا $\tau = 0.01$)، الـ target parameters $W^-$ بتمشي ببطء ورا اللي اتدربت جديد:

$$W^- := \tau\,W_{\text{new}} + (1-\tau)\,W^-$$

المعاملين دول hyperparameters ولازم مجموعهم يبقى واحد؛ هم بيتحكموا في قد إيه بتتحرك بقوة ناحية القيم الجديدة. في طرف من الأطراف، $W := 1 \cdot W_{\text{new}} + 0 \cdot W$ هي بالظبط النسخة الصلبة الأصلية. بالـ soft update بتقبل حتة صغيرة بس من الشبكة الجديدة كل مرة، فجولة تدريب واحدة مش محظوظة ما تقدرش تبوّظ تقديرك لـ $Q(s,a)$ فجأة. عملياً ده بيخلي التدريب يوصل لحل بشكل أوثق، بتذبذب أو انحراف أقل.

الرسم اللي تحت بيوضح الفكرتين: الـ target weights ماشية ببطء ورا الـ online weights تحت الـ soft updates، والتدريب على mini-batches صغيرة متاخدة من replay buffer كبير.

![](../Charts/chart-soft-updates.png)

بإضافة الـ mini-batching والـ soft updates، الـ lunar lander — وهو تطبيق معقد وصعب بشكل معقول — ممكن يشتغل كويس جداً وينزل بأمان. اللي جاي نظرة قصيرة على وضع الـ reinforcement learning كمجال النهاردة.

## جرّب بنفسك

1. الـ replay buffer بتاعك فيه 10,000 tuple وانت بتدرّب على mini-batches من 1,000. بتكسب إيه وبتتنازل عن إيه مقارنة بالتدريب على الـ 10,000 كلهم كل مرة؟
2. لو $W = 2.0$ و$W_{\text{new}} = 3.0$، $W$ هتبقى كام بعد soft update واحدة بـ $\tau = 0.01$؟ وهتبقى كام بعد hard update؟

## لينكات

- اللي قبله: [[14 - Algorithm refinement epsilon-greedy policy - عربي]]
- اللي بعده: [[16 - The state of reinforcement learning - عربي]]
