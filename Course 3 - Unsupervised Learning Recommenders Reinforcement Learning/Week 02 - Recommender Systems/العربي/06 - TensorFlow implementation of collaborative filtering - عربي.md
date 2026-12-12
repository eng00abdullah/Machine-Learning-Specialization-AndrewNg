# TensorFlow implementation of collaborative filtering

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 6 من 15 (11 دقايق) — النسخة الإنجليزي: [[06 - TensorFlow implementation of collaborative filtering]]

TensorFlow معروف أكتر كأداة لبناء neural networks، بس هو مفيد جداً كمان لخوارزميات تانية زي collaborative filtering. السبب الرئيسي إن gradient descent محتاج مشتقات الـ cost function، وTensorFlow بيقدر يحسب المشتقات دي لوحده تلقائياً. إنت بتكتب إزاي الـ cost $J$ بتتحسب، وهو بيطلعلك حدود المشتقات اللي محتاجها عشان تقللها، من غير ما تعمل calculus بإيدك.

## مثال صغير الأول

افتكر صورة Course 1 وإحنا بنظبط $w$ في linear regression مع $b = 0$، فالموديل $f(x) = wx$ وgradient descent بيكرر:

$$w := w - \alpha \frac{\partial}{\partial w} J(w)$$

(وفيه تحديث شبهه لـ $b$ لو بتظبط $b$ كمان). الجزء الصعب ممكن يكون حساب حد المشتقة ده. عشان نشوف TensorFlow بيساعد إزاي، خد cost بسيطة جداً: $J = (wx - 1)^2$، يعني مثال تدريب واحد $y = 1$ والتوقع $wx$ ومفيش $b$.

```python
w = tf.Variable(3.0)   # parameter to optimize, starts at 3.0
x = 1.0
y = 1.0
alpha = 0.01

for iter in range(30):
    with tf.GradientTape() as tape:
        f = w * x
        J = (f - y) ** 2
    dJdw = tape.gradient(J, w)
    w.assign_add(-alpha * dJdw)
```

لما تعرّف `w` على إنه `tf.Variable` إنت كده بتقول لـ TensorFlow إن $w$ ده parameter عايز تظبطه. جوه بلوك `with tf.GradientTape() as tape:` بتحسب التوقع والـ cost، وTensorFlow بيسجل تسلسل العمليات اللي اتعملت عشان يحسب $J$. التسجيل ده هو اللي بيخلي الـ automatic differentiation ممكن: بعدها `tape.gradient(J, w)` بيديك $\frac{\partial J}{\partial w}$ من غير ما تشتق أي حاجة بنفسك. وبعدين بتاخد خطوة gradient عادية، تطرح $\alpha$ مضروبة في المشتقة. متغيرات TensorFlow محتاجة معاملة خاصة شوية، وعشان كده التحديث بيستخدم `assign_add` بدل الإسناد العادي — وفي الـ practice lab كل الـ syntax ده هيتدهولك جاهز، فمش لازم تحفظه.

بنبدأ من $w = 3$، TensorFlow بيجيب الميل عند النقطة دي، ياخد خطوة، يحسب المشتقة تاني، وهكذا لحد ما $w$ يستقر عند القيمة المثلى $w = 1$. الخاصية دي اسمها **autodiff** (automatic differentiation). هتسمع ناس بتقول "autograd" كمان؛ بدقة ده اسم software package معينة للـ automatic differentiation، بس الناس بتستخدم الكلمة لنفس الفكرة. وPyTorch بيدعم autodiff برضه.

## Collaborative filtering بالـ autodiff

طالما المشتقات بتيجي ببلاش، إنت مش مربوط بـ gradient descent العادي — تقدر تستخدم optimizer أقوى زي Adam. الشكل العام في collaborative filtering بيبقى كده:

```python
optimizer = tf.keras.optimizers.Adam(learning_rate=...)  # learning rate as specified

for iter in range(200):
    with tf.GradientTape() as tape:
        cost_value = cofi_cost_func(X, W, b, Ynorm, R, num_users, num_movies, lambda_)
    grads = tape.gradient(cost_value, [X, W, b])
    optimizer.apply_gradients(zip(grads, [X, W, b]))
```

الـ cost function هنا هي بتاعة collaborative filtering من الفيديوهات اللي فاتت: بتاخد features الأفلام $X$، وparameters المستخدمين $W$ و$b$، والتقييمات بعد الـ mean normalization اللي هي `Ynorm`، ومصفوفة $R$ اللي بتعلّم على الخانات اللي فيها تقييم فعلاً، وعدد المستخدمين $n_u$ (`num_users`)، وعدد الأفلام $n_m$ (`num_movies`)، وparameter الـ regularization اللي هو $\lambda$. شغلك إنت بس إنك تنفذ الـ cost دي صح. الـ gradient tape بيسجل إزاي الـ cost اتحسبت، و`tape.gradient` بيرجع المشتقات بالنسبة لـ $X$ و$W$ و$b$ كلهم مرة واحدة، وAdam optimizer بيطبق التحديث. و`zip` في آخر سطر بترتب كل gradient مع المتغير بتاعه بالترتيب اللي `apply_gradients` مستنيه.

للمقارنة، gradient descent العادي على المشكلة دي كان هيحدّث كل واحد من $W$ و$b$ و$X$ لوحده بالمشتقة الجزئية بتاعته، ويكرر لحد الـ convergence. مع autodiff وAdam، TensorFlow بيهتم بكل الميكانيكا دي عنك.

أثناء التدريب، الـ cost المفروض تنزل بثبات مع الـ iterations بينما $X$ و$W$ و$b$ كلهم بيتظبطوا في نفس الوقت، وده اللي الرسم اللي تحت بيوريه.

![](../Charts/chart-tf-collaborative.png)

الـ practice lab بيستخدم dataset حقيقية — MovieLens dataset (من Harper وKonstan) فيها أفلام حقيقية قيّمها ناس حقيقيين — فهتشوف الخوارزمية بتعمل إيه على تقييمات حقيقية.

## ليه مش Dense layers و model.fit؟

ممكن تسأل ليه مش بنعمل ده بالوصفة المعتادة: Dense layers وبعدين `model.compile` و`model.fit`. السبب إن cost الـ collaborative filtering مش بتركب بسهولة في Dense layer ولا في أنواع الـ layers القياسية التانية بتاعة الـ neural networks. فبدل كده بتنفذ الـ cost function بنفسك وبتعتمد على autodiff بتاع TensorFlow وعلى Adam optimizer بتاعه يعملوا الشغل التقيل. لو الموديل بتاعك عبارة عن stack من layers قياسية، وصفة compile/fit تمام؛ ولو مش كده، الأدوات الأقل مستوى دي لسه بتديك طريقة فعالة تنفذ بيها خوارزمية التعلم.

## جرّب بنفسك

1. في المثال الصغير، $J = (wx - 1)^2$ مع $x = 1$ و$w$ بيبدأ من 3. قيمة $\frac{\partial J}{\partial w}$ في البداية كام؟ وأول خطوة gradient هتحرك $w$ لفوق ولا لتحت؟
2. في كود collaborative filtering، `tape.gradient` بياخد مشتقات بالنسبة لإيه التلات حاجات؟ وليه التلاتة محتاجين تحديث؟

## لينكات

- اللي قبله: [[05 - Mean normalization - عربي]]
- اللي بعده: [[07 - Finding related items - عربي]]
