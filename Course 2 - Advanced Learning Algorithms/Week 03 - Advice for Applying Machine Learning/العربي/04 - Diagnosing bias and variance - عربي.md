# 04 - Diagnosing bias and variance

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 4 من 17 (8 دقايق) — النسخة الإنجليزي: [[04 - Diagnosing bias and variance]]

## تقرا الـ bias والـ variance من رقمين

الموديل تقريباً عمره ما بيشتغل كويس من أول مرة. السؤال تجرب إيه بعد كده، والـ bias/variance من أنفع الـ diagnostics لده. بـ feature واحدة تقدر تشوفها في رسم: خط مستقيم ($d=1$) بيعمل underfitting، يعني high bias؛ وpolynomial من الدرجة الرابعة ($d=4$) بيعمل overfitting، يعني high variance؛ وquadratic ($d=2$) شكله مظبوط. بـ features كتير مش هتعرف ترسم $f$، فاستخدم $J_{train}$ و$J_{cv}$ بدل كده.

- High bias (underfitting، $d=1$): $J_{train}$ عالي، يعني مش شغال كويس حتى على الـ training set. و$J_{cv}$ عالي برضه، وعادةً قريب من $J_{train}$.
- High variance (overfitting، $d=4$): $J_{train}$ قليل، بس $J_{cv}$ أعلى بكتير من $J_{train}$، وبتتكتب $J_{cv} \gg J_{train}$. يعني شغال أحسن بكتير على data شافها من data ما شافهاش.
- مظبوط ($d=2$): $J_{train}$ قليل و$J_{cv}$ قليل برضه، مش أسوأ بكتير من $J_{train}$. ما فيش ولا مشكلة من الاتنين.

فالعلامتين اللي تفتكرهم: $J_{train}$ عالي يعني high bias؛ و$J_{cv} \gg J_{train}$ يعني high variance.

## الأخطاء بتتحرك إزاي مع الدرجة

ارسم الأخطاء ضد درجة الـ polynomial $d$ (من غير regularization). كل ما $d$ تزيد، الموديل بيظبط على الـ training data أحسن وأحسن، فـ $J_{train}$ بيقل على طول. بس $J_{cv}$ على شكل U: عالي عند $d=1$ (underfitting)، قليل في النص ($d=2$ هنا)، وعالي تاني عند $d=4$ وبعدها (overfitting). النص بس هو المظبوط، وعشان كده الـ quadratic بيكسب في cross-validation error.

الرسم اللي تحت بيوري $J_{train}$ بيقل مع الدرجة بينما $J_{cv}$ بينزل في النص ويطلع تاني.

![](../Charts/chart-bias-variance.png)

## الاتنين مع بعض

أحياناً الموديل بيبقى عنده high bias وhigh variance في نفس الوقت. نادر في linear regression البسيط، بس بيحصل مع neural networks. العلامة إن $J_{train}$ عالي و$J_{cv}$ أعلى منه بكتير كمان. تخيل موديل بيعمل overfitting في جزء من الـ input space ومش بيظبط حتى على الـ training data في جزء تاني. أغلب التطبيقات عندها أساساً مشكلة واحدة من الاتنين، بس الاتنين مع بعض ممكنين.

كل ما تدرّب موديل، شوف قد إيه من المشكلة bias وقد إيه variance. ده بيقولك نوع الإصلاح اللي تجربه بعد كده.

## جرّب بنفسك

1. موديل A: $J_{train}$ عالي و$J_{cv}$ عالي وقريب منه. موديل B: $J_{train}$ قليل و$J_{cv}$ أعلى بكتير. أنهي high bias وأنهي high variance؟
2. كل ما درجة الـ polynomial تزيد من غير regularization، بيحصل إيه لـ $J_{train}$، وليه $J_{cv}$ بينزل وبعدين يطلع؟

## لينكات

- اللي قبله: [[03 - Model selection and training cross validation test sets - عربي]]
- اللي بعده: [[05 - Regularization and bias variance - عربي]]
