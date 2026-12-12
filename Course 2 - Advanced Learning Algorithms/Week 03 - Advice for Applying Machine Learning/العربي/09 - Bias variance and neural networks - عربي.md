# Bias variance and neural networks

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 9 من 17 (6 دقايق) — النسخة الإنجليزي: [[09 - Bias variance and neural networks]]

## الهروب من الـ tradeoff

مع الـ polynomials فيه bias–variance tradeoff: البسيط أوي (خطي) يدي high bias، والمعقد أوي يدي high variance، وبتختار حاجة في النص زي التربيعي وتظبط $\lambda$. الشبكات العصبية الكبيرة مع بيانات كتير بتدي مخرج من الـ tradeoff ده. الشبكة الكبيرة المتدربة على dataset صغيرة لمتوسطة هي low bias machine: كبّرها كفاية وتقريباً دايماً هتقدر تظبط الـ training set كويس، طالما الـ training set مش ضخمة.

## الوصفة

1. درّب، وبعدين قارن $J_{train}$ بـ baseline زي أداء الإنسان. لو عالي، عندك high bias: استخدم شبكة أكبر (hidden layers أكتر أو hidden units أكتر في كل layer) وكرر لحد ما الـ training error يقرب من هدفك.
2. بعدين بص على $J_{cv}$. لو الشبكة كويسة على التدريب ومش كويسة على الـ cross-validation، الفرق ده يعني high variance: هات بيانات أكتر، درّب تاني، ولف في الحلقة من جديد.

الرسم اللي تحت بيوري الحلقة دي: صلّح الـ bias بشبكة أكبر الأول، وبعدين صلّح الـ variance ببيانات أكتر.

![](../Charts/chart-nn-bias-variance.png)

الحدود عملية: الشبكات الأكبر بتبقى غالية حسابياً (الـ GPUs بتساعد جداً هنا)، وأحياناً ببساطة مش هتقدر تجيب بيانات أكتر. وخلي بالك إن المشكلة اللي عندك ممكن تتغير أثناء التطوير — تصلح الـ bias يظهر الـ variance، وهكذا.

## الأكبر (تقريباً) عمره ما بيبقى أسوأ

قلق شائع: الشبكة الكبيرة أوي هتعمل overfitting؟ مع regularization مختارة كويس، الشبكة الأكبر عادةً بتعمل زي الأصغر أو أحسن منها. التكلفة الأساسية هي تدريب وinference أبطأ، مش أداء أسوأ.

Regularization الشبكة شكله زي ما تتوقع — متوسط الـ loss زائد $\frac{\lambda}{2m}\sum w^2$ مجموع على كل الـ weights (الـ $b$ عادةً مش بتتعملها regularization، والفرق ضئيل). وفي TensorFlow بتضيفها لكل layer:

```python
layer = Dense(..., activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(0.01))
```

هنا 0.01 هي قيمة $\lambda$، وتقدر تستخدم نفس القيمة لكل الـ layers.

خلاصتين: الشبكة الأكبر بالكاد بتضر لو عملت regularization صح (هي بس بتبطأ الدنيا)، والشبكة الكبيرة عادةً low bias، ففي العملي غالباً بتلاقي نفسك بتحارب الـ variance مش الـ bias.

## جرّب بنفسك

1. الـ $J_{train}$ بتاع شبكتك قريب من خطأ الإنسان بس $J_{cv}$ فوقه بكتير. حسب الوصفة، تعمل إيه بعد كده، وليه مش تصغّر الشبكة؟
2. ليه الوصفة بتبص على الـ training error قبل الـ cross-validation error؟

## لينكات

- اللي قبله: [[08 - Deciding what to try next revisited - عربي]]
- اللي بعده: [[10 - Iterative loop of ML development - عربي]]
