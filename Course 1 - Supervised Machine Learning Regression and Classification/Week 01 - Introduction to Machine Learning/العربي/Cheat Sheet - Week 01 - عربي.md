# Cheat Sheet - Week 01: Introduction to Machine Learning

## الـ machine learning إيه؟

- التعريف (Arthur Samuel، الخمسينات): مجال الدراسة اللي بيدي الكمبيوتر القدرة يتعلم من غير ما يتبرمج بشكل صريح.
- برنامج Samuel للـ checkers لعب عشرات الآلاف من الماتشات ضد نفسه وبقى أحسن من Samuel. الدرس: فرص تعلم أكتر = أداء أحسن.
- موجود في كل حتة أصلاً: ترتيب البحث، tag الصور، التوصيات، voice-to-text، spam filters، توربينات الرياح، التشخيص الطبي، فحص المصانع البصري.
- McKinsey: حوالي 13 تريليون دولار قيمة مضافة في السنة بحلول 2030، أغلبها بره صناعة السوفتوير.
- الـ AGI (ذكاء بمستوى الإنسان) لسه بعيد؛ والـ learning algorithms هي الطريق المعتقد ليه.

## Supervised قدام unsupervised

- Supervised: يتعلم x -> y من أمثلة فيها إجابات صح (labels). حوالي 99% من قيمة الـ ML الاقتصادية النهاردة.
  - Regression: التنبؤ برقم من احتمالات لا نهائية (سعر بيت: 150 ألف، 183 ألف، ...).
  - Classification: التنبؤ بـ category من مجموعة صغيرة (حميد 0 / خبيث 1، قطة/كلب؛ وممكن 3 classes أو أكتر).
- Unsupervised: الداتا فيها x بس، مفيش y. اكتشف الهيكل بنفسك.
  - Clustering: تجميع النقط الشبه بعض (Google News، أنواع DNA، market segmentation).
  - Anomaly detection: تعليم على الأحداث غير المعتادة (اكتشاف الاحتيال).
  - Dimensionality reduction: ضغط داتا كبيرة لأصغر بكتير، بفقدان معلومات قليل.

## الـ notation

- $x$ = input feature، و$y$ = output target، و$m$ = عدد أمثلة التدريب.
- $(x^{(i)}, y^{(i)})$ = مثال التدريب رقم i. الرقم اللي فوق index مش أس.
- $\hat{y} = f(x)$ = التنبؤ (تقدير)؛ و$y$ = القيمة الحقيقية.
- بيوت Portland: $m = 47$، أول مثال $x^{(1)} = 2104$ قدم مربع و$y^{(1)} = 400$ (400 ألف دولار). بيت 1,250 قدم مربع تنبؤه حوالي 220-250 ألف دولار.

## Linear regression بمتغير واحد (univariate)

$$f_{w,b}(x) = wx + b$$

- $w$ = الـ slope، و$b$ = الـ y-intercept. الـ parameters (coefficients/weights) هي اللي التدريب بيظبطها.
- أمثلة: $w=0, b=1.5$ خط مسطح بيتنبأ بـ 1.5؛ و$w=0.5, b=0$ slope 0.5 من نقطة الأصل؛ و$w=0.5, b=1$ slope 0.5 وintercept 1.

## الـ cost function (squared error)

$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)^2$$

- الـ error = $\hat{y}^{(i)} - y^{(i)}$. القسمة على $m$ عشان الـ cost ما تكبرش مع حجم الداتا؛ والـ 2 الزيادة بتخلي المشتقات نضيفة.
- الهدف: تقليل $J(w,b)$. $J$ صغيرة = الخط راكب كويس.
- المبسطة $f(x) = wx$ على (1,1) و(2,2) و(3,3): $J(1) = 0$ و$J(0.5) \approx 0.58$ و$J(0) \approx 2.33$ و$J(-0.5) \approx 5.25$. و$J(w)$ parabola على شكل U.
- باتنين parameters: $J(w,b)$ طبق 3D. الـ contour plot = ellipses بتكلفة متساوية؛ والأقل في مركز أصغر ellipse. مثال وحش: $w = -0.15$ و$b = 800$ (بعيد عن المركز، cost عالية). مسطح: $w = 0$ و$b = 360$.

## Gradient descent

كرر لحد الـ convergence، تحديث متزامن:

$$w := w - \alpha \frac{d}{dw} J(w,b), \qquad b := b - \alpha \frac{d}{db} J(w,b)$$

- $\alpha$ = learning rate (موجب صغير، زي 0.01)، بيتحكم في حجم الخطوة. المشتقة = slope خط المماس، بتتحكم في الاتجاه.
- Slope موجب ← $w$ بتقل (اتحرك شمال). Slope سالب ← $w$ بتزيد (اتحرك يمين). الإشارة دايماً بتشاور لتحت.
- ابدأ من أي حتة (شائع: $w = 0$ و$b = 0$)؛ العرض استخدم $w = -0.1$ و$b = 900$.
- $\alpha$ صغير أوي: شغال بس بطيء جداً. $\alpha$ كبير أوي: بيعدّي الهدف، الـ cost بتزيد، وممكن يتباعد.
- عند أقل نقطة المشتقة بصفر، فـ $w$ بتفضل ($w = 5$ و$\alpha = 0.1$: $5 - 0.1 \times 0 = 5$).
- الخطوات بتصغر تلقائياً قرب أقل نقطة لأن المشتقة بتصغر، حتى مع $\alpha$ ثابت.
- التحديث المتزامن: احسب التحديثين من $w, b$ القدام (متغيرات temp)، وبعدين اسند الاتنين.
- الـ local minima: الـ costs اللي مش طبق (neural nets) ممكن تحبسك حسب البداية. Cost الـ linear regression convex: global minimum واحدة، ودايماً بيوصل مع $\alpha$ معقول.

## Gradient descent للـ linear regression

$$\frac{d}{dw} J = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x^{(i)}, \qquad \frac{d}{db} J = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)$$

- الـ 2 من التربيع بتختصر مع الـ 2 في $1/(2m)$.
- Batch gradient descent: كل خطوة بتستخدم كل الـ $m$ أمثلة تدريب.

## مرجع كود سريع

```python
import numpy as np

def compute_cost(w, b, x, y):
    return np.sum((w * x + b - y) ** 2) / (2 * len(x))

def gradient_descent(x, y, w, b, alpha, iterations):
    m = len(x)
    for _ in range(iterations):
        err = w * x + b - y
        dj_dw = np.sum(err * x) / m
        dj_db = np.sum(err) / m
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b
    return w, b
```

## لينكات

- [[01 - Welcome to machine learning - عربي]]
- [[02 - Applications of machine learning - عربي]]
- [[03 - What is machine learning - عربي]]
- [[04 - Supervised learning part 1 - عربي]]
- [[05 - Supervised learning part 2 - عربي]]
- [[06 - Unsupervised learning part 1 - عربي]]
- [[07 - Unsupervised learning part 2 - عربي]]
- [[08 - Jupyter Notebooks - عربي]]
- [[09 - Linear regression model part 1 - عربي]]
- [[10 - Linear regression model part 2 - عربي]]
- [[11 - Cost function formula - عربي]]
- [[12 - Cost function intuition - عربي]]
- [[13 - Visualizing the cost function - عربي]]
- [[14 - Visualization examples - عربي]]
- [[15 - Gradient descent - عربي]]
- [[16 - Implementing gradient descent - عربي]]
- [[17 - Gradient descent intuition - عربي]]
- [[18 - Learning rate - عربي]]
- [[19 - Gradient descent for linear regression - عربي]]
- [[20 - Running gradient descent - عربي]]
