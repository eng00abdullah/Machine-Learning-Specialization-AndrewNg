# الـ Cost function for logistic regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 3: Classification
الفيديو 4 من 8 (11 دقيقة) — النسخة الإنجليزي: [[04 - Cost function for logistic regression]]

## الـ squared error مش نافع هنا

الـ cost function بتقيس الـ parameters $\vec{w}, b$ راكبة على الـ training set قد إيه ($m$ مثال، $n$ feature، $y \in \{0,1\}$)، عشان تقدر تختار parameters أحسن. في linear regression الـ squared error cost **convex** — طبق فيه minimum واحد global، وgradient descent بينزل له بثقة.

حط الـ sigmoid جوه نفس الـ squared error cost والسطح بيبقى **non-convex**: متموج، وفيه local minima كتير gradient descent ممكن يعلق فيها. فـ squared error اختيار وحش لـ logistic regression. محتاجين cost تانية ترجع convex.

الرسم التوضيحي ده بيقارن الشكلين:

![](../Charts/chart-convex-cost.png)

## Loss على مثال واحد، cost على المجموعة كلها

اكتب الـ cost كمتوسط **losses** على كل مثال: $J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} L\left(f(\vec{x}^{(i)}), y^{(i)}\right)$. في linear regression الـ loss كانت $\frac{1}{2}(f(\vec{x}) - y)^2$. في logistic regression، عرّف الـ loss بحالتين:

$$L(f(\vec{x}), y) = \begin{cases} -\log(f(\vec{x})) & \text{if } y = 1 \\ -\log(1 - f(\vec{x})) & \text{if } y = 0 \end{cases}$$

## ليه الـ loss دي منطقية

حالة $y = 1$ (ورم malignant): الـ loss هي $-\log(f)$. بما إن $f$ دايماً في $[0, 1]$، الجزء ده بس من المنحنى هو المهم. اتنبأ قريب من 1 والـ loss قريبة من 0 — تقريباً جبتها صح. اتنبأ 0.5 والـ loss متوسطة ($-\log 0.5 \approx 0.69$). اتنبأ 0.1 — 10% احتمال بس، والورم malignant فعلاً — والـ loss بتقفز لحوالي 2.30. وكل ما $f \to 0$ الـ loss بتطير لما لا نهاية: الـ algorithm بيتدفع بقوة إنه ميتنبأش قريب من 0 أبداً لما الحقيقة 1.

حالة $y = 0$: الـ loss هي $-\log(1 - f)$، صورة المراية. اتنبأ قريب من 0، loss قريبة من 0. اتنبأ 0.999 — "متأكد 99.9% إنه malignant" وهو benign فعلاً — والـ loss بتنفجر ناحية ما لا نهاية.

الحالتين في صورة واحدة:

![](../Charts/chart-logistic-loss.png)

في الحالتين: كل ما التنبؤ بعد عن الـ label الحقيقي، الـ loss أعلى، وبتكبر بلا حدود للتنبؤات الغلط الواثقة.

## المكسب: cost convex

بالـ loss دي، الـ cost الكلية $J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} L\left(f(\vec{x}^{(i)}), y^{(i)}\right)$ بتبقى convex — طبق ناعم — فـ gradient descent يتوثق فيه إنه يوصل للـ global minimum. (إثبات الـ convexity بره نطاق الكورس.) لاقي $\vec{w}, b$ اللي بيقللوا $J$ ويبقى عندك parameters كويسة لـ logistic regression.

## جرّب بنفسك

1. الـ label الحقيقي $y = 1$ والموديل اتنبأ $f(\vec{x}) = 0.9$. الـ loss كام؟ ولو اتنبأ $0.01$؟
2. ليه squared error تمام مع linear regression بس مشكلة أول ما الـ sigmoid يدخل جواها؟

## لينكات

- اللي قبله: [[03 - Decision boundary - عربي]]
- اللي بعده: [[05 - Simplified Cost Function for Logistic Regression - عربي]]
