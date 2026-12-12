# Cheat Sheet - Week 04: Decision Trees

الكورس: Advanced Learning Algorithms (Andrew Ng, Coursera)

## الموديل

الـ decision tree بيصنف بالمشي من **الـ root node** لتحت عبر **decision nodes** (كل واحدة بتختبر feature واحدة، انزل شمال أو يمين) لحد **leaf node**، اللي بتعمل الـ prediction. مثال القطط: 10 أمثلة، 5 قطط / 5 كلاب، features هي ear shape (pointy/floppy) وface shape (round/not round) وwhiskers (موجودة/مش موجودة).

## الـ entropy (عدم النقاء)

بـ $p_1$ = نسبة الأمثلة الموجبة و$p_0 = 1 - p_1$:

$$H(p_1) = -p_1 \log_2(p_1) - p_0 \log_2(p_0)$$

- $H = 0$: نقي (class واحد كله). $H = 1$: خليط 50/50، الأقل نقاءً.
- أمثلة: 3/3 قطط/كلاب $H = 1$؛ 5 قطط وكلب $H \approx 0.65$؛ قطتين و4 كلاب $H \approx 0.92$.
- اتفاق: $0 \log 0 = 0$. الـ Gini معيار عدم نقاء شبهه بتقدمه المكتبات.

## الـ information gain (اختيار التقسيم)

$$\text{IG} = H(p_1^{root}) - \left[ w^{left} H(p_1^{left}) + w^{right} H(p_1^{right}) \right]$$

$w$ = نسبة الأمثلة اللي راحت كل ناحية. اختار الـ feature صاحبة **أعلى** information gain. عند root القطط: ear shape ‏0.28، whiskers ‏0.12، face shape ‏0.03 ← اقسم على ear shape.

## بناء الشجرة (recursive)

اقسم عند الـ root، وبعدين ابنِ شجر فرعية recursively على المجموعتين الشمال واليمين. اوقف تقسيم لما:

- النود 100% class واحد (entropy صفر)
- الـ maximum depth هيتعدى (الـ root = depth صفر)
- الـ information gain أقل من threshold
- عدد الأمثلة في النود أقل من threshold (الـ leaf بتتوقع الـ majority class)

أشجار أكبر بتظبط دوال أعقد بس بتعمل overfit أكتر؛ المكتبات عندها قيم افتراضية كويسة.

## أنواع الـ features

- **Categorical بـ $k$ قيمة** ← one-hot encoding: ‏$k$ feature ثنائية، واحدة بس بـ 1. وبتدخل neural networks / logistic regression كمان.
- **Continuous** ← اقسم على "feature $\le$ threshold"؛ جرّب نقط النص بين القيم المرتبة (10 أمثلة ← 9 عتبات)، احتفظ بالعتبة صاحبة أعلى information gain، قارن بباقي الـ features. مثال الوزن: $\le 8$ ‏IG 0.24، $\le 9$ ‏IG 0.61، $\le 13$ ‏IG 0.40.

## Regression trees (optional)

الـ leaves بتتوقع **متوسط** أهداف التدريب بتاعتها. اختار التقسيمات **بالنقصان في الـ variance** بدل الـ entropy: variance الـ root 20.51؛ نقصان ear shape ‏8.84، whiskers ‏6.22، face shape ‏0.64 ← ear shape. توقعات الـ leaves في المثال: 8.35 و9.2 و17.70 و9.90 باوند.

## الـ ensembles

شجرة واحدة حساسة: تغيير مثال واحد ممكن يغير تقسيم الـ root والشجرة كلها. **الـ tree ensemble** بيدرب أشجار كتير وياخد تصويت أغلبية.

**Sampling with replacement**: اسحب $m$ مثال من أمثلة التدريب الـ $m$، ورجع كل واحد بعد اختياره. التكرارات والغيابات بتحصل؛ المجموعة الجديدة شبه الأصلية بس مختلفة.

**Bagging / random forest**: كرر $B$ مرة — أعد السحب، درّب شجرة — وبعدين صوّت. $B \approx 100$ نموذجية؛ أكبر عمره ما بيضر بس المكاسب بتثبت. الـ random forest بيضيف: عند كل نود، اختار التقسيم من مجموعة فرعية عشوائية من $k$ من الـ $n$ features بس، عادةً $k = \sqrt{n}$.

**Boosting / XGBoost**: كل شجرة جديدة بتركز على الأمثلة اللي الأشجار اللي قبلها صنفتها غلط (deliberate practice). XGBoost = eXtreme Gradient Boosting: سريعة، open source، regularization مدمجة، أوزان أمثلة بدل إعادة سحب حرفية، قيم افتراضية ممتازة. `XGBClassifier` للـ classification و`XGBRegressor` للـ regression.

## الأشجار قصاد الـ neural networks

| | Decision trees / ensembles | Neural networks |
|---|---|---|
| بيانات tabular (structured) | ممتازة؛ جرّب XGBoost الأول | متنافسة |
| Unstructured (صورة/صوت/نص) | مش منصوح بيها | مفضلة |
| سرعة التدريب | سريعة ← تكرار سريع | ممكن تبقى بطيئة |
| قابلية التفسير | شجرة واحدة صغيرة أيوه؛ ensemble كبير لأ | لأ |
| Transfer learning | لأ | أيوه، مهم مع بيانات قليلة |
| أنظمة موديلات | درّب شجرة واحدة في المرة | تدريب مشترك بالـ gradient descent |

## فحص الكود (week04_code.py)

الـ entropy/IG على بيانات القطط بيطابق الفيديو: ear ‏0.28، face ‏0.03، whiskers ‏0.12. على dataset tabular فيها 2000 مثال: دقة اختبار الشجرة الواحدة 0.837، شجرة depth-4 ‏0.857، random forest (100 شجرة) 0.902، gradient boosting ‏0.903.
