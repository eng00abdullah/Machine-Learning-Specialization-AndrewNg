# Deciding what to try next revisited

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 8 من 17 (9 دقايق) — النسخة الإنجليزي: [[08 - Deciding what to try next revisited]]

## راجعين لمثال البيوت

قبل كده كان عندنا regularized linear regression بيتنبأ بأسعار البيوت وبيعمل أخطاء كبيرة مش مقبولة، وكان فيه ست أفكار نجربها بعد كده. دلوقتي نقدر نصنفهم: تلاتة من الستة بيصلحوا الـ high bias، والتلاتة التانيين بيصلحوا الـ high variance. عشان كده فحص $J_{train}$ و$J_{cv}$ الأول مهم — بيقولك أنهي نص من القايمة يستاهل وقتك.

## كل حل بيروح فين

| الفكرة | بيصلح | ليه |
|---|---|---|
| هات أمثلة تدريب أكتر | High variance | البيانات الزيادة مش بتعمل كتير للـ high bias، بس بتساعد جداً لو بتعمل overfitting على training set صغيرة |
| جرّب مجموعة features أصغر | High variance | features أقل ومش مكررة يعني مرونة أقل للـ overfitting |
| هات features إضافية | High bias | الحجم لوحده مش هيتنبأ بالسعر؛ عدد أوض النوم والأدوار والعمر بيدوا الموديل معلومات كانت ناقصاه |
| ضيف polynomial features | High bias | الخط المستقيم مش هيظبط الـ training set؛ $x^2, x^3, \dots$ بيخلوه يظبط أحسن |
| قلّل $\lambda$ | High bias | وزن أقل للـ regularization ووزن أكبر لظبط الـ training set |
| زوّد $\lambda$ | High variance | بيجبر الـ fit يبقى أنعم وأقل تعرجاً فيعمم أحسن |

النمط: الـ high variance يعني بسّط الموديل (features أقل، $\lambda$ أكبر) أو هات بيانات أكتر. والـ high bias يعني الموديل مش شغال كويس حتى على الـ training set، فخليه أقوى (features أكتر، polynomial features، $\lambda$ أصغر).

تحذير واحد: متحاولش تصلح الـ high bias بتصغير الـ training set. ده بيخلي الـ training error شكله أحسن بس بيبوّظ الـ cross-validation error والأداء الفعلي. مترميش أمثلة تدريب عشان كده أبداً.

الـ bias والـ variance بيتعلموا في وقت قصير بس، زي ما قال واحد من طلبة الدكتوراه القدام عند Andrew، بياخدوا عمر عشان تتقنهم. بس العادة العملية بسيطة: كل ما تدرب موديل، قرر الأول عنده high bias ولا high variance، وبعدين اختار خطوتك الجاية من النص المناسب من القايمة.

## جرّب بنفسك

1. موديل البيوت عندك $J_{train}$ قريب من خطأ الإنسان بس $J_{cv}$ أعلى بكتير. أنهي تلات أفكار من الجدول يستاهلوا التجربة؟
2. زميلك اقترح يقلل $\lambda$ ويضيف polynomial features عشان يصلح الـ overfitting. إيه الغلط في الخطة دي؟

## لينكات

- اللي قبله: [[07 - Learning curves - عربي]]
- اللي بعده: [[09 - Bias variance and neural networks - عربي]]
