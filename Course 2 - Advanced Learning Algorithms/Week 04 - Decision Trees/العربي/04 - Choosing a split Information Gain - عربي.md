# Choosing a split Information Gain

الكورس: Advanced Learning Algorithms — الأسبوع 4: Decision Trees
الفيديو 4 من 14 (10 دقايق) — النسخة الإنجليزي: [[04 - Choosing a split Information Gain]]

## الفكرة: اختار التقسيم اللي بيقلل الـ entropy أكتر حاجة

عند أي نود، جرّب كل الـ features واختار اللي تقسيمها بيقلل عدم النقاء أكتر حاجة. النقصان في الـ entropy اسمه **information gain**.

## التلات تقسيمات المرشحة عند الـ root

الـ root فيه 5 قطط و5 كلاب، فـ $p_1^{root} = 0.5$ و$H(0.5) = 1$، أقصى عدم نقاء.

**Ear shape:** شمال 4/5 قطط ($p_1 = 0.8$، $H \approx 0.72$)، يمين 1/5 قطط ($p_1 = 0.2$، $H \approx 0.72$).

**Face shape:** شمال 4/7 قطط ($H \approx 0.99$)، يمين 1/3 قطط ($H \approx 0.92$).

**Whiskers:** شمال 3/4 قطط، يمين 2/6 قطط.

كل تقسيم بيدي رقمين entropy. عشان نقارن التقسيمات برقم واحد، بناخد **متوسط مرجح (weighted average)** للـ entropy الشمال واليمين، مرجح بنسبة الأمثلة اللي راحت كل ناحية. مجموعة كبيرة مش نقية أسوأ من مجموعة صغيرة مش نقية، فالمجموعات اللي فيها أمثلة أكتر بتتحسب أكتر.

## الـ information gain

بالاتفاق بنحسب النقصان مقارنة بعدم التقسيم أصلاً:

$$\text{Information gain} = H(p_1^{root}) - \left[ w^{left} H(p_1^{left}) + w^{right} H(p_1^{right}) \right]$$

حيث $w^{left}$ و$w^{right}$ نسب الأمثلة اللي راحت شمال ويمين، و$p_1^{left}$ و$p_1^{right}$ نسب القطط في كل مجموعة.

للتلات features:

- Ear shape: ‏$1 - [\frac{5}{10} H(0.8) + \frac{5}{10} H(0.2)] = 0.28$
- Face shape: ‏$1 - [\frac{7}{10} H(4/7) + \frac{3}{10} H(1/3)] = 0.03$
- Whiskers: ‏$1 - [\frac{4}{10} H(0.75) + \frac{6}{10} H(1/3)] = 0.12$

الرسم اللي تحت بيقارن التلاتة information gain جنب بعض.

![](../Charts/chart-info-gain.png)

Ear shape بتكسب بـ 0.28، فالـ root بيقسم عليها.

## ليه بنقيس النقصان؟

جزء منه اتفاق، بس هو مفيد كمان: واحد من معايير الإيقاف إنك توقف تقسيم لما الـ information gain يبقى أقل من threshold — لو التقسيم بالكاد بيقلل الـ entropy، هو بس بيكبر الشجرة وبيخاطر بالـ overfitting.

## جرّب بنفسك

1. تقسيم بيبعت 8 من 10 أمثلة شمال بـ entropy 0.5، و2 يمين بـ entropy صفر. الـ entropy عند الـ root واحد. الـ information gain كام؟
2. ليه بنستخدم المتوسط المرجح بدل متوسط عادي للـ entropy الاتنين؟

## لينكات

- اللي قبله: [[03 - Measuring purity - عربي]]
- اللي بعده: [[05 - Putting it together - عربي]]
