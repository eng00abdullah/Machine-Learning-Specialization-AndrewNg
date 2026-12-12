# الـ Visualizing the cost function

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 13 من 20 (8 دقايق) — النسخة الإنجليزي: [[13 - Visualizing the cost function]]

## اتنين parameters: الطبق

نرجع للموديل الكامل $f(x) = wx + b$ على داتا البيوت. اختيار وحش الأول: $w = 0.06$ و$b = 50$ بيقلل تقدير الأسعار على طول.

بـ parameter واحد، $J(w)$ كانت منحنى على شكل U. باتنين parameters، $J(w,b)$ هي نفس الفكرة في 3D: طبق (طبق شوربة، طبق عشا، أرجوحة شبكية — اختار اللي يعجبك). كل نقطة على السطح اختيار واحد لـ $(w, b)$؛ وارتفاعها هو الـ cost $J(w,b)$.

سطح $J(w,b)$ ثلاثي الأبعاد لداتا شبه داتا البيوت:

![](../Charts/chart-cost-surface.png)

## الـ contour plots

الـ **contour plot** بيرسم نفس الـ function في 2D، زي خريطة طبوغرافية لجبل (Ng بيستخدم جبل فوجي). قطّع الطبق أفقياً عند ارتفاعات مختلفة؛ كل شريحة ellipse (بيضاوي) من النقط اللي كلها عندها نفس الـ cost بالظبط. المحاور: $w$ أفقي و$b$ رأسي. وأقل نقطة في مركز أصغر ellipse.

نفس الـ cost function كـ contour plot — ellipses بتكلفة متساوية، والأقل في النص:

![](../Charts/chart-cost-contour.png)

تلات نقط مختلفة على نفس الـ ellipse عندهم $(w, b)$ مختلفة بس $J$ متطابقة — وفي مثال الفيديو التلاتة fits وحشة، لأن الـ ellipse ده بعيد عن المركز.

تخيل إنك باصص على الطبق من فوق من طيارة: البيضاويات عند نفس الارتفاع، وقاع الطبق في نص أصغر بيضاوي.

## جرّب بنفسك

1. الـ ellipse الواحد في الـ contour plot بيمثل إيه؟
2. أقل نقطة لـ $J(w,b)$ فين على الـ contour plot، وبتقابل إيه على رسم الداتا؟

## لينكات

- اللي قبله: [[12 - Cost function intuition - عربي]]
- اللي بعده: [[14 - Visualization examples - عربي]]
