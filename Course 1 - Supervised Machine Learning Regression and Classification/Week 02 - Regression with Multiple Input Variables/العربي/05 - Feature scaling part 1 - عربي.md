# الـ Feature scaling part 1

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 5 من 14 (10 دقايق) — النسخة الإنجليزي: [[05 - Feature scaling part 1]]

## حجم الـ feature قدام حجم الـ parameter

اتنبأ بسعر بيت بـ featureين: $x_1$ = الحجم، من 300 لـ 2,000 قدم مربع، و$x_2$ = عدد أوض النوم، من 0 لـ 5. خد بيت $x_1 = 2000$ و$x_2 = 5$ وسعره 500 ألف دولار.

جرّب $w_1 = 50$ و$w_2 = 0.1$ و$b = 50$: التنبؤ $= 50 \times 2000 + 0.1 \times 5 + 50$، أكتر من 100,000 ألف دولار. بعيد خالص.

بدّلهم، $w_1 = 0.1$ و$w_2 = 50$ و$b = 50$: التنبؤ $= 0.1 \times 2000 + 50 \times 5 + 50 = 200 + 250 + 50 = 500$، يعني 500 ألف دولار بالظبط.

النمط: **لما الـ feature تاخد قيم كبيرة، الـ parameter الكويس ليها بيبقى صغير؛ ولما الـ feature تاخد قيم صغيرة، الـ parameter بتاعها بيبقى كبير.** لأن $w_1$ بيضرب في رقم كبير (الحجم)، فحتى تغيير صغير جداً في $w_1$ بيحرّك التنبؤ والـ cost كتير. تغيير $w_2$ محتاج تغيير أكبر بكتير عشان يفرق.

## ده بيعمل إيه في الـ gradient descent

في contour plot للـ $J(w_1, w_2)$، الـ $w_1$ بيتراوح حوالي 0 لـ 1 بس، بينما $w_2$ بيتراوح حوالي 10 لـ 100، فالـ contours بتبقى ellipses طويلة ورفيعة. الـ gradient descent على contours رفيعة بيتنطط رايح جاي وقت طويل قبل ما يلاقي الـ minimum.

الـ **feature scaling** بيصلّح ده: حوّل الداتا بحيث كل feature تاخد range متقارب، مثلاً $x_1$ و$x_2$ الاتنين بين 0 و1. الـ contours بتبقى مدورة زي الدواير، والـ gradient descent بياخد طريق مباشر أكتر للـ global minimum.

الـ contours الرفيعة من غير scaling وطريق متعرج، قدام الـ contours المدورة بعد الـ scaling:

![](../Charts/chart-feature-scaling-contours.png)

الخلاصة: features بـ ranges مختلفة جداً بتخلي الـ gradient descent بطيء. إعادة تحجيمها لـ ranges متقاربة بتسرّعه بشكل ملحوظ. إزاي تعمل إعادة التحجيم فعلاً، ده الفيديو اللي جاي.

## جرّب بنفسك

1. feature بتتراوح 0 لـ 100,000 وتانية 0 لـ 1. أنهي واحدة غالباً هتاخد الـ parameter الأصغر، وليه؟
2. ليه الـ contours الطويلة الرفيعة بتخلي الـ gradient descent يتنطط بدل ما يروح على طول؟

## لينكات

- اللي قبله: [[04 - Gradient descent for multiple linear regression - عربي]]
- اللي بعده: [[06 - Feature scaling part 2 - عربي]]
