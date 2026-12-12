# الـ Cost function with regularization

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 13 من 14 (6 دقايق) — النسخة الإنجليزي: [[13 - Cost function with regularization]]

## معاقبة الـ parameters الكبيرة

الفكرة الأول: خد الـ polynomial الـ overfit من الدرجة الرابعة وضيف عقوبة للـ cost، زي $+ 1000 \, w_3^2 + 1000 \, w_4^2$. الطريقة الوحيدة تخلي الـ cost المعدل ده صغير هي تخلي $w_3$ و$w_4$ قريبين من 0، وده بيلغي تقريباً الـ features $x^3$ و$x^4$ ويرجع التركيب قريب من الـ quadratic الكويس.

النسخة العامة: غالباً متعرفش مقدماً أنهي من الـ 100 feature بتوعك مهمين، فعاقب **كل** الـ $w_j$ حاجة بسيطة. الـ cost function الـ regularized:

$$J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

- الحد الأول: الـ squared error cost العادي. تصغيره بيركّب على داتا التدريب.
- الحد التاني: **regularization term**. تصغيره بيخلي الـ parameters صغيرين، يعني موديل أبسط وأنعم وأقل تموّجاً، وأقل عرضة للـ overfitting.
- $\lambda$ (lambda) هو **regularization parameter**. بيتحكم في المقايضة بين الهدفين، زي ما $\alpha$ بيتحكم في حجم الخطوة.
- تحجيم $\frac{\lambda}{2m}$ (نفس $2m$ بتاعة الحد الأول) بيخلي $\lambda$ الكويس أرجح يكمل شغال لو حجم داتا التدريب $m$ كبر.
- بالاتفاق $b$ مش بيتعاقب. الفرق صغير جداً في الحالتين.

## اختيار lambda: الطرفين

- $\lambda = 0$: مفيش regularization خالص. منحنى متموّج زيادة، overfit.
- $\lambda$ ضخم، مثلاً $\lambda = 10^{10}$: الطريقة الوحيدة للتصغير هي $w_1, w_2, w_3, w_4 \approx 0$، فـ $f(x) \approx b$، خط مستقيم أفقي. Underfit.
- $\lambda$ في النص، just right: خلي كل الـ features، وخد منحنى ناعم راكب كويس.

نفس الـ polynomial من الدرجة الرابعة عند الطرفين وفي النص:

![](../Charts/chart-regularization-lambda.png)

بعدين، مع الـ model selection، هتشوف طرق منهجية لاختيار $\lambda$.

## جرّب بنفسك

1. في الـ cost الـ regularized، كل حد من الحدين بيدفع الـ algorithm يعمل إيه؟
2. إيه اللي بيحصل لما $\lambda \to 0$ ولما $\lambda$ يبقى ضخم؟

## لينكات

- اللي قبله: [[12 - Addressing overfitting - عربي]]
- اللي بعده: [[14 - Regularized linear regression - عربي]]
