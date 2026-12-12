# 06 - Establishing a baseline level of performance

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 6 من 17 (6 دقايق) — النسخة الإنجليزي: [[06 - Establishing a baseline level of performance]]

## مثال speech recognition

الناس كتير بتدور على النت من موبايلاتها بالكلام، زي "What is today's weather؟" أو "Coffee shops near me". افترض إن نظام speech recognition جاب $J_{train}=10.8\%$ خطأ (بيفرّغ 89.2% من مقاطع الـ training مظبوط تماماً، وبيغلط في حاجة في الـ 10.8% الباقيين) و$J_{cv}=14.8\%$. هل 10.8% training error يعتبر عالي؟ شكله عالي، وده يقترح high bias.

بس قيس human level performance: ناس بتتكلم اللغة بطلاقة بيفرّغوا نفس المقاطع وبيجيبوا 10.6% خطأ. ليه عالي كده؟ مقاطع كتير فيها دوشة، وأجزاء محدش يقدر يفهمها. لو البشر بيغلطوا 10.6%، توقع إن الـ algorithm يعمل أحسن بكتير مش واقعي.

فقارن بالـ baseline ده. الفجوة بين الـ baseline والـ training error بس $10.8-10.6=0.2\%$: الموديل قريب من مستوى البشر على الـ training set، فالـ bias مش هي المشكلة فعلاً. الفجوة بين الـ training والـ cross-validation error هي $14.8-10.8=4.0\%$، أكبر بكتير. الـ algorithm ده عنده أساساً مشكلة variance.

## الفجوتين

الـ baseline level of performance هو الخطأ اللي تقدر بشكل معقول تأمل توصله. طرق تحدده بيها:

- Human level performance، خصوصاً للـ unstructured data زي الصوت والصور والنصوص، اللي البشر شاطرين فيها جداً.
- أداء algorithm منافس أو سابق، لو تقدر تقيسه.
- تخمين مبني على خبرة سابقة.

أحياناً الـ baseline بيبقى 0%، لو الأداء المثالي هو الهدف. للكلام اللي فيه دوشة بيبقى أعلى من صفر بكتير.

وبعدين احكم بفجوتين:

- فجوة الـ baseline لـ $J_{train}$: لو كبيرة، مشكلة high bias.
- فجوة $J_{train}$ لـ $J_{cv}$: لو كبيرة، مشكلة high variance.

الرسم اللي تحت بيوري الفجوتين دول لمثال الكلام، فجوة bias صغيرة وفجوة variance كبيرة.

![](../Charts/chart-baseline-gaps.png)

مثال تاني: فجوة baseline لـ training قدرها 4.4%، و$J_{cv}$ أعلى من $J_{train}$ بشوية بس. ده high bias: الـ training error أعلى بكتير من اللي البشر بيحققوه، بس الـ cross-validation أسوأ بحاجة بسيطة.

والاتنين ممكن يحصلوا: فجوة baseline لـ training قدرها 4.4% مع فجوة training لـ cv قدرها 4.7% يعني high bias وhigh variance مع بعض. على أمل مش كتير.

فبدل ما تسأل "الـ training error بتاعي كبير؟"، اسأل "هو كبير بالنسبة للـ baseline اللي آمل أوصله، زي أداء البشر؟" وبشكل منفصل، "هل $J_{cv}$ أكبر بكتير من $J_{train}$؟" الإجابتين دول بيقولولك المشكلة فين.

## جرّب بنفسك

1. Baseline 10.6% و$J_{train}=10.8\%$ و$J_{cv}=14.8\%$. احسب الفجوتين وقول ده أساساً bias ولا variance.
2. موديل تاني عنده فجوة baseline لـ training قدرها 4.4% وفجوة training لـ cv قدرها 4.7%. تستنتج إيه؟

## لينكات

- اللي قبله: [[05 - Regularization and bias variance - عربي]]
- اللي بعده: [[07 - Learning curves - عربي]]
