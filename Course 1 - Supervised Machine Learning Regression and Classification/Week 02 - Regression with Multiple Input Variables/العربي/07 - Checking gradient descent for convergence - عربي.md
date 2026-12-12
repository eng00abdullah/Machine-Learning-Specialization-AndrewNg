# الـ Checking gradient descent for convergence

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 7 من 14 (6 دقايق) — النسخة الإنجليزي: [[07 - Checking gradient descent for convergence]]

## ارسم الـ learning curve

تعرف منين إن الـ gradient descent بيقرب فعلاً من الـ global minimum؟ ارسم الـ **learning curve**: الـ cost $J$ على المحور الرأسي، و**عدد الـ iterations** على المحور الأفقي. كل نقطة هي $J$ محسوبة بالـ parameters بعد عدد التحديثات ده. يعني النقطة عند 100 iteration هي cost الـ $\vec{w}, b$ اللي عندك بعد 100 تحديث؛ والنقطة عند 200 بعد 200 تحديث.

خلي بالك ده رسم مختلف عن اللي فات: المحور الأفقي iterations، مش parameter زي $w$.

الـ learning curve الصحي بينقص، وبعدين يثبت لما يحصل convergence:

![](../Charts/chart-learning-curve.png)

## قراية المنحنى

- لو الـ gradient descent متنفذ صح، $J$ لازم **ينقص بعد كل iteration**. لو $J$ زاد مرة، يا إما $\alpha$ مختار غلط (غالباً كبير أوي) يا إما فيه bug في الكود.
- لما المنحنى يثبت، مثلاً على 300 iteration ويبقى مسطح على 400، الـ gradient descent عمل convergence تقريباً: iterations أكتر مش هتنقص $J$ كتير.
- عدد الـ iterations اللي الـ convergence بياخده بيختلف كتير: 30 في تطبيق، و1,000 أو 100,000 في تطبيق تاني. متقدرش تعرف مقدماً، وعشان كده بترسم المنحنى.

## اختبار convergence تلقائي

خلي $\epsilon$ رقم صغير، مثلاً $\epsilon = 0.001 = 10^{-3}$. لو $J$ نقص بأقل من $\epsilon$ في iteration واحدة، اعلن convergence. عملياً اختيار threshold $\epsilon$ كويس صعب، فالنظر للرسم غالباً أأمن، وكمان بينبهك بدري لو فيه حاجة غلط.

## جرّب بنفسك

1. الـ learning curve بتاعك بينقص، وبعدين ينط لفوق عند iteration 50. إيه السببين المحتملين؟
2. ليه اختبار الـ convergence التلقائي بـ $\epsilon$ صعب تعتمد عليه؟

## لينكات

- اللي قبله: [[06 - Feature scaling part 2 - عربي]]
- اللي بعده: [[08 - Choosing the learning rate - عربي]]
