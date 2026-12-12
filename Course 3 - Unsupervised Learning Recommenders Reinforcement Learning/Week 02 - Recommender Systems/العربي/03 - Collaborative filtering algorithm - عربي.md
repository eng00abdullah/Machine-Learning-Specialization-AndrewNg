# Collaborative filtering algorithm

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 3 من 15 (13 دقايق) — النسخة الإنجليزي: [[03 - Collaborative filtering algorithm]]

## طب لو معندناش الـ features؟

الفيديو اللي فات افترض إن كل فيلم جاي معاه features: $x_1$ للـ romance و$x_2$ للـ action، واتعلمنا parameters الـ users اللي هي $w^{(j)}, b^{(j)}$ بـ linear regression. دلوقتي افترض إن قيم الـ features دي مش معروفة، علامات استفهام بدل أرقام. هل نقدر نتعلم الـ features من بيانات التقييمات نفسها؟

عشان نشوف إزاي، تخيل إننا عارفين parameters الـ users أصلاً بطريقة ما. قول إن Alice وBob عندهم $w = [5, 0]$ و$b = 0$ (بيهتموا بالـ romance بس)، وCarol وDave عندهم $w = [0, 5]$ و$b = 0$ (بيهتموا بالـ action بس). هنعرف بعدين الـ parameters دي جت منين، دلوقتي خدها كمعطيات. وبما إن كل الـ $b$ بصفر في المثال ده، هشيلها من الكتابة شوية.

افتكر إن التوقع للـ user رقم $j$ على الفيلم $i$ هو $w^{(j)} \cdot x^{(i)} + b^{(j)}$. بص على الفيلم الأول Love at Last: Alice وBob ادوله 5، وCarol وDave ادوله صفر، فعايزين:

$$w^{(1)} \cdot x^{(1)} \approx 5, \quad w^{(2)} \cdot x^{(1)} \approx 5, \quad w^{(3)} \cdot x^{(1)} \approx 0, \quad w^{(4)} \cdot x^{(1)} \approx 0$$

أنهي $x^{(1)}$ تحقق الأربعة دول؟ جرّب $x^{(1)} = [1, 0]$: ساعتها $[5,0] \cdot [1,0] = 5$ لـ Alice وBob، و$[0,5] \cdot [1,0] = 0$ لـ Carol وDave. بالظبط التقييمات اللي شفناها. فالـ features $[1, 0]$ — romance خالص ومفيش action — تخمين معقول جداً للفيلم ده، واستنتجناه بس من طريقة تقييم الأربعة users ليه.

نفس الحيلة بتشتغل مع كل فيلم: لو عارف parameters الـ users، اختار features $x^{(i)}$ تخلي التقييمات المتوقعة قريبة من التقييمات الحقيقية للفيلم ده.

ده بيشتغل بس عشان كذا user قيّموا نفس الفيلم. لو user واحد بس، زي الـ linear regression العادي، مفيش معلومات كفاية عشان تخترع الـ features من الصفر. إن users كتير يقيّموا نفس الـ items هو العنصر الأساسي، ومنه جاي اسم collaborative filtering: الـ users بيتعاونوا ويدوك فكرة عن طبيعة كل item، وده بعدين بيساعد في التنبؤ بتقييمات users تانيين.

## الـ cost function لتعلم الـ features

لو عارفين parameters كل الـ users $w^{(1)}, b^{(1)}, \dots, w^{(n_u)}, b^{(n_u)}$، دي cost للـ features $x^{(i)}$ بتاعة فيلم معين $i$ — squared error على الـ users اللي قيّموه، زائد regularization:

$$J(x^{(i)}) = \frac{1}{2} \sum_{j:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{k=1}^{n} \left( x_k^{(i)} \right)^2$$

تقليل دي بالنسبة لـ $x^{(i)}$ بيختار features بتفسر أحسن التقييمات اللي الفيلم $i$ خدها. وعشان نتعلم features كل الأفلام الـ $n_m$، بنجمع على الأفلام:

$$J(x^{(1)}, \dots, x^{(n_m)}) = \frac{1}{2} \sum_{i=1}^{n_m} \sum_{j:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{i=1}^{n_m} \sum_{k=1}^{n} \left( x_k^{(i)} \right)^2$$

ده شيء ملفت مقارنة بأغلب مشاكل الـ machine learning، اللي الـ features فيها لازم تيجي من بره. هنا الـ algorithm بيتعلمها بنفسه.

## نجمع النصين مع بعض

فبقى عندنا طريقتين:

- لو عارف الـ features $x$، اتعلم parameters الـ users اللي هي $w, b$ (الفيديو اللي فات).
- لو عارف parameters الـ users $w, b$، اتعلم الـ features $x$ (الفيديو ده).

بس إحنا بنبدأ من غير ولا واحدة فيهم. الحيلة إننا نجمع الـ cost functions الاتنين في واحدة ونقلل بالنسبة لكل حاجة مرة واحدة. خد بالك إن حدود الـ squared error هي في الحقيقة نفس المجموع مكتوب بطريقتين: مرة بنجمع على الـ users الأول وبعدين على الأفلام اللي كل user قيّمها، ومرة بنجمع على الأفلام الأول وبعدين على الـ users اللي قيّموا كل فيلم. في الحالتين بنضيف حد لكل زوج (user، فيلم) فيه تقييم موجود. فالـ cost المجمعة هي:

$$J(w, b, x) = \frac{1}{2} \sum_{(i,j):\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j=1}^{n_u} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2 + \frac{\lambda}{2} \sum_{i=1}^{n_m} \sum_{k=1}^{n} \left( x_k^{(i)} \right)^2$$

وهنا $w, b$ معناها بشكل عام parameters كل الـ users، و$x$ معناها features كل الأفلام. حدين الـ regularization جايين واحد من كل نص: واحد بيعاقب أوزان الـ users الكبيرة، والتاني بيعاقب قيم الـ features الكبيرة.

الرسم اللي تحت بيوري الفكرة في مساحة الـ features: الأفلام بتتحط حسب الـ features اللي اتعلمتها، والـ vector $w$ بتاع كل user بيشاور في اتجاه الأفلام اللي بيحبها.

![](../Charts/chart-collaborative-filtering.png)

## Gradient descent على w وb وx مع بعض

في الـ linear regression الـ cost كانت دالة في $w$ و$b$ بس، والـ gradient descent كان بيحدّثهم. هنا $x$ كمان parameter في النموذج، فبناخد partial derivatives بالنسبة لتلات مجموعات الـ parameters ونحدّثهم كلهم. لو كتبنا $\hat{y}^{(i,j)} = w^{(j)} \cdot x^{(i)} + b^{(j)}$ للتوقع، الـ gradients هي:

$$\frac{\partial J}{\partial w_k^{(j)}} = \sum_{i:\, r(i,j)=1} \left( \hat{y}^{(i,j)} - y^{(i,j)} \right) x_k^{(i)} + \lambda w_k^{(j)}$$

$$\frac{\partial J}{\partial b^{(j)}} = \sum_{i:\, r(i,j)=1} \left( \hat{y}^{(i,j)} - y^{(i,j)} \right)$$

$$\frac{\partial J}{\partial x_k^{(i)}} = \sum_{j:\, r(i,j)=1} \left( \hat{y}^{(i,j)} - y^{(i,j)} \right) w_k^{(j)} + \lambda x_k^{(i)}$$

والتحديثات هي خطوات الـ gradient descent المعتادة، لكل user $j$ وفيلم $i$ وfeature $k$:

$$w_k^{(j)} := w_k^{(j)} - \alpha \frac{\partial J}{\partial w_k^{(j)}}, \qquad b^{(j)} := b^{(j)} - \alpha \frac{\partial J}{\partial b^{(j)}}, \qquad x_k^{(i)} := x_k^{(i)} - \alpha \frac{\partial J}{\partial x_k^{(i)}}$$

خد بالك من التماثل: الـ gradient بتاع $w^{(j)}$ فيه features الأفلام $x^{(i)}$، والـ gradient بتاع $x^{(i)}$ فيه أوزان الـ users $w^{(j)}$. كل طرف بيتعلم من التاني، وده بالظبط التعاون اللي الاسم بيشير ليه. تشغيل ده بيلاقي قيم كويسة لـ $w$ و$b$ و$x$ في نفس الوقت، رغم إننا بدأنا مش عارفين ولا واحدة فيهم. وبعد التدريب، اتنبأ بأي تقييم ناقص بـ $w^{(j)} \cdot x^{(i)} + b^{(j)}$ ورشح الـ items صاحبة أعلى توقعات.

حاجة تاخد بالك منها: الـ features اللي بتتعلم مش لازم يكون ليها معنى مفهوم للبشر زي romance وaction. الـ algorithm بيلاقي أي $n$ أرقام لكل فيلم (ولكل user) بتفسر التقييمات كويس.

لحد دلوقتي كل حاجة كانت بتقييمات نجوم. بس حالة شائعة جداً هي الـ binary labels — الـ user عمل like أو favourite أو click على item، أو ما عملش. الفيديو الجاي هيعمم الـ algorithm للحالة دي.

## جرّب بنفسك

1. افترض $w^{(1)} = [5, 0]$ و$w^{(3)} = [0, 5]$ (والاتنين $b = 0$)، وفيلم خد صفر من Alice و5 من Carol. أنهي features $x^{(i)}$ تناسب التقييمين دول؟
2. في الـ cost المجمعة $J(w, b, x)$، ليه فيه حدين regularization مش حد واحد؟

## لينكات

- اللي قبله: [[02 - Using per-item features - عربي]]
- اللي بعده: [[04 - Binary labels favs likes and clicks - عربي]]
