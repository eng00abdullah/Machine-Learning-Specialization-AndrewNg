# الـ Feature engineering

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 9 من 14 (8 دقايق) — النسخة الإنجليزي: [[09 - Feature engineering]]

## تصميم features بدل ما تاخدها زي ما هي

اختيار الـ features ممكن يأثر تأثير ضخم على الأداء. في تطبيقات عملية كتير، اختيار أو هندسة الـ features الصح خطوة حاسمة.

مثال: التنبؤ بسعر بيت من قطعة الأرض. $x_1$ = الـ frontage (عرض قطعة الأرض)، و$x_2$ = عمق قطعة الأرض. الموديل العادي:

$$f_{\vec{w},b}(\vec{x}) = w_1 x_1 + w_2 x_2 + b$$

بس حدسك بيقول إن **مساحة** الأرض غالباً بتتنبأ بالسعر أحسن من العرض والعمق منفصلين. فعرّف feature جديدة:

$$x_3 = x_1 \times x_2 \quad \text{(area of the lot)}$$

واستخدم $f_{\vec{w},b}(\vec{x}) = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$. دلوقتي الـ algorithm يقدر يتعلم من الداتا أنهي أهم: الـ frontage ولا العمق ولا المساحة.

ده **feature engineering**: استخدام معرفتك أو حدسك بالمشكلة لتصميم features جديدة، غالباً بتحويل أو دمج الـ features الأصلية، عشان تسهّل على الـ algorithm يعمل تنبؤات دقيقة. انت مش محبوس في الـ features اللي بدأت بيها بالصدفة.

نوع من الـ feature engineering بيخليك تركّب منحنيات، مش خطوط مستقيمة بس. ده الفيديو اللي جاي.

## جرّب بنفسك

1. عندك عرض البيت وعمقه. ليه $x_3 = x_1 x_2$ ممكن تساعد أكتر من استخدام $x_1$ و$x_2$ بس؟
2. بكلامك، الـ feature engineering إيه؟

## لينكات

- اللي قبله: [[08 - Choosing the learning rate - عربي]]
- اللي بعده: [[10 - Polynomial regression - عربي]]
