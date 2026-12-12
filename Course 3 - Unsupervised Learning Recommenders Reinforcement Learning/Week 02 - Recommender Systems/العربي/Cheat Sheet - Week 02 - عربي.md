# Cheat Sheet - Week 02: Recommender Systems

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning (Andrew Ng, Coursera)

## المشكلة والترميز

الـ recommender system بيتنبأ المستخدم هيقيّم العناصر اللي لسه ما قيّمهاش بإيه، وبعدين يرشحله العناصر اللي تنبؤها أعلى. المثال اللي ماشي معانا: 4 مستخدمين (Alice وBob وCarol وDave) بيقيّموا 5 أفلام من 0 لـ 5 نجوم، وفيه خانات فاضية.

- $n_u$ = عدد المستخدمين (4)، $n_m$ = عدد العناصر/الأفلام (5).
- $r(i,j) = 1$ لو المستخدم $j$ قيّم الفيلم $i$، وغير كده $0$.
- $y^{(i,j)}$ = تقييم المستخدم $j$ للفيلم $i$ (معرّف بس لما $r(i,j) = 1$).
- $m^{(j)}$ = عدد الأفلام اللي المستخدم $j$ قيّمها.

## لو عندك features لكل عنصر

افترض إن كل فيلم عنده features اسمها $x^{(i)}$ (مثلاً $x_1$ = قد إيه رومانسي، $x_2$ = قد إيه أكشن؛ Love at Last هو $[0.9, 0]$ وNonstop Car Chases هو $[0.1, 1.0]$). اتنبأ بتقييم المستخدم $j$ للفيلم $i$ زي الـ linear regression، بس بباراميترز مختلفة لكل مستخدم:

$$\hat{y}^{(i,j)} = w^{(j)} \cdot x^{(i)} + b^{(j)}$$

Alice بـ $w^{(1)} = [5, 0]$ و$b^{(1)} = 0$ بتتنبأ لـ Cute Puppies of Love ($x = [0.99, 0]$) بـ $4.95$. اتعلم باراميترز كل المستخدمين بتقليل الآتي، مجموع على كل المستخدمين وعلى الأزواج المقيّمة بس:

$$J = \frac{1}{2} \sum_{(i,j):\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j=1}^{n_u} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

(القسمة على $m^{(j)}$ ممكن تتشال؛ دي ثابت ومش بتغير الحل الأمثل.)

## Collaborative filtering: اتعلم الـ features كمان

في العادة معندكش features كويسة للعناصر. الـ collaborative filtering بيتعلمها: $x^{(i)}$ بتبقى باراميتر بيتعلم من التقييمات نفسها، لأن مستخدمين كتير قيّموا نفس الفيلم. لو Alice وBob عندهم $w = [5, 0]$ وCarol وDave عندهم $w = [0, 5]$، يبقى Love at Last (تقييماته 5، 5، 0، 0) لازم $x^{(1)} \approx [1, 0]$.

cost واحدة مشتركة على $w$ و$b$ و$x$ — حد الخطأ التربيعي هو نفس المجموع على الأزواج المقيّمة، زائد regularization على $w$ وعلى $x$ الاتنين:

$$J(w, b, x) = \frac{1}{2} \sum_{(i,j):\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j,k} \left( w_k^{(j)} \right)^2 + \frac{\lambda}{2} \sum_{i,k} \left( x_k^{(i)} \right)^2$$

قلّلها بـ gradient descent (أو Adam)، وحدّث $w^{(j)}$ و$b^{(j)}$ و$x^{(i)}$ كلهم مع بعض. ابدأ $x$ و$w$ بقيم عشوائية صغيرة (مش أصفار، وإلا التماثل عمره ما هيتكسر). الـ features المتعلمة مش لازم تقابل رومانسي/أكشن أو أي حاجة ليها اسم.

## Binary labels

لـ favs/likes/clicks، $y^{(i,j)} \in \{0, 1\}$. استخدم logistic regression بدل كده: اتنبأ بـ

$$P(y^{(i,j)} = 1) = g\left( w^{(j)} \cdot x^{(i)} + b^{(j)} \right), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

وقلّل الـ logistic loss (cross-entropy) على الأزواج المقيّمة، زائد نفس الـ regularization على $w$ و$x$. باقي الـ collaborative filtering زي ما هو.

## Mean normalization

مستخدمة جديدة Eve ما قيّمتش أي حاجة، الـ regularization هيديها $w^{(5)} = [0, 0]$ و$b^{(5)} = 0$، فكل تنبؤاتها صفر — ملهاش لازمة. الحل: احسب متوسط تقييم كل فيلم $\mu_i$ (في المثال $\mu = [2.5, 2.5, 2, 2.25, 1.25]$)، درّب على $y^{(i,j)} - \mu_i$، وزوّد $\mu_i$ تاني وقت التنبؤ:

$$\hat{y}^{(i,j)} = w^{(j)} \cdot x^{(i)} + b^{(j)} + \mu_i$$

كده Eve ($w = 0$، $b = 0$) بيتنبأ لها بمتوسطات الأفلام — بداية معقولة. وده بيساعد الـ optimization عموماً كمان.

## التنفيذ بـ TensorFlow

الـ collaborative filtering مش بيتركب على Dense layers و`model.fit` لأن الـ cost مخصوصة. بدل كده: خلي $X$ و$W$ و$b$ عبارة عن `tf.Variable`، اكتب الـ cost $J$ جوه `tf.GradientTape`، خلي الـ autodiff يحسب الـ gradients (`tape.gradient`)، وطبّقها بـ Adam (`tf.keras.optimizers.Adam`)، مثلاً 200 iteration. عمرك ما بتشتق بإيدك. الـ practice lab بيستخدم داتا MovieLens الحقيقية.

## إيجاد عناصر شبيهة

بعد ما تتعلم features العناصر $x^{(i)}$، العناصر الشبيهة بالفيلم $i$ هي اللي مسافتها أصغر:

$$\left\| x^{(k)} - x^{(i)} \right\|^2$$

خد أصغر $k$ مسافة (من غير $i$ نفسه) — دي ترشيحات "more like this".

## Collaborative مقابل content-based filtering

| | Collaborative filtering | Content-based filtering |
|---|---|---|
| تمثيل العنصر | $x^{(i)}$ متعلمة من التقييمات | محسوبة من features العنصر (النوع، الممثلين، ...) |
| تمثيل المستخدم | $w^{(j)}$ متعلمة من التقييمات | محسوبة من features المستخدم (السن، الذوق، ...) |
| عنصر جديد (cold start) | مشكلة: مفيش تقييمات، مفيش $x^{(i)}$ | تمام، لو features بتاعته معروفة |
| مستخدم جديد | مشكلة: مفيش تقييمات | تمام، لو features المستخدم معروفة |
| محتاج feature engineering | لا | أيوه، للمستخدمين والعناصر |

## Deep learning للـ content-based filtering

شبكتين (towers): شبكة مستخدم بتحول features المستخدم لفيكتور $v_u$، وشبكة عنصر بتحول features العنصر لـ $v_m$ (نفس البعد، مثلاً 32). التقييم المتنبأ بيه هو الـ dot product:

$$\hat{y} = v_u \cdot v_m$$

درّب الشبكتين مع بعض على التقييمات المشاهدة بـ squared-error cost (أو logistic للـ binary labels). في الكود: موديلين `Sequential` من Dense layers (ReLU في النص، وآخر layer فيها 32 وحدة)، اعمل normalize لـ $v_u$ و$v_m$ لطول واحد (`l2_normalize`، بيشتغل أحسن شوية)، اجمعهم بـ Keras `Dot` layer، ودرّب بـ MSE. ميزة إضافية: احسب $v_m$ لكل العناصر مرة واحدة مقدماً، فتقييم مستخدم ضد الكتالوج كله يبقى مجرد dot products.

## الترشيح من كتالوج كبير

تقييم 10 مليون عنصر لكل مستخدم بشبكة كبيرة بطيء جداً، فقسّمها خطوتين:

1. **Retrieval**: ولّد مجموعة مرشحين حوالي 1000 عنصر معقول بطريقة رخيصة (مثلاً شبه اللي المستخدم حبه، أو المشهور في تصنيفات بيتصفحها).
2. **Ranking**: شغّل الموديل الكامل على المرشحين دول بس، رتّب، واعرض الأوائل.

الـ retrieval لازم يكون سريع وواسع؛ الـ ranking ممكن يكون أبطأ وأدق. لو الـ retrieval فاته عنصر، الـ ranking عمره ما هيرشحه.

## الاستخدام الأخلاقي

الـ recommenders بتشكل اللي الناس بتشوفه، فخليك شفاف إن فيه ترشيحات بتحصل وليه تقريباً؛ ادي المستخدم تحكم (مثلاً "وريني أقل من ده")؛ خد بالك من feedback loops بتضيق اللي المستخدم بيشوفه (filter bubbles) أو بتضخم محتوى متطرف لأن الـ engagement سهل قياسه؛ خليك حذر مع التصنيفات الحساسة والمستخدمين الضعاف؛ وافتكر إن الهدف اللي بتحسّنه (clicks، watch time) اختيار ليه عواقب، مش إعداد محايد.

## PCA (اختياري): تقليل عدد الـ features

الـ **principal component analysis** بيضغط داتا $n$ بعد لـ $K < n$ بعد مع الاحتفاظ بأكبر قدر ممكن من الـ variance. استخدامات: نقط 2-D قريبة من خط تبقى 1-D؛ نقط 3-D قريبة من مستوى تبقى 2-D؛ visualization؛ تسريع التعلم.

الخوارزمية:

1. Mean normalization (وfeature scaling لو الـ features مداها مختلف جداً): $x^{(i)} \leftarrow x^{(i)} - \mu$.
2. احسب مصفوفة الـ covariance $\Sigma = \frac{1}{m} \sum_i x^{(i)} (x^{(i)})^T$ والـ SVD بتاعها: `[U, S, V] = svd(Sigma)`. أعمدة $U$ هي الـ principal components مرتبة بالأهمية.
3. خد أول $K$ عمود كـ $U_{reduce}$ ($n \times K$) واسقط:

$$z^{(i)} = U_{reduce}^T x^{(i)}$$

4. إعادة بناء تقريبية: $x_{approx}^{(i)} = U_{reduce} z^{(i)}$.

اختيار $K$: أصغر $K$ يحتفظ بـ 99% على الأقل من الـ variance (95% شائع برضه):

$$\frac{\sum_{k=1}^{K} S_{kk}}{\sum_{k=1}^{n} S_{kk}} \ge 0.99$$

بالمثل، متوسط مربع خطأ الإسقاط على التباين الكلي $\le 0.01$. في الكود: `sklearn.decomposition.PCA(n_components=K)`، أو اختار $K$ من `explained_variance_ratio_`. ما تستخدمش PCA لمنع الـ overfitting — استخدم regularization بدلها؛ وجرّب التعلم من غير PCA الأول، وزودها بس لو محتاجها (سرعة/visualization).

## فحص الكود (week02_code.py)

Collaborative filtering من الصفر (NumPy، 40 فيلم x 25 مستخدم، 5 features، 439 تقييم مشاهد، mean normalization، lambda = 1): الـ cost نزلت 300.75 -> 57.15 على 3000 epoch؛ RMSE 0.236 نجمة على التقييمات المشاهدة و0.703 نجمة على اللي مش مشاهدة (الاختبار الحقيقي). PCA بالـ SVD على داتا 500 x 10 فضاؤها الحقيقي 3-D: الـ variance المحتفظ بيها 52.17% و83.13% و98.09% لـ K = 1 و2 و3؛ أصغر K يحتفظ بـ >= 99% هو K = 6؛ نسبة خطأ إسقاط K = 3 هي 0.0191.
