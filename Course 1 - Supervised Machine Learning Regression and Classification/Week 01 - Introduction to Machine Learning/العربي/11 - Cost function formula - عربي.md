# الـ Cost function formula

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 11 من 20 (9 دقايق) — النسخة الإنجليزي: [[11 - Cost function formula]]

## الـ parameters w و b

$w$ و$b$ هما **parameters** الموديل — المتغيرات اللي بتظبطها أثناء التدريب عشان تحسّنه. وبيتسموا كمان coefficients أو weights. كل $(w, b)$ مختلفة بتدّي خط مختلف:

- $w = 0$ و$b = 1.5$: $f(x) = 1.5$، خط أفقي. دايماً بيتنبأ بـ 1.5. هنا $b$ هو الـ **y-intercept**، مكان ما الخط بيقطع المحور الرأسي.
- $w = 0.5$ و$b = 0$: $f(x) = 0.5x$. عند $x = 2$ التنبؤ 1. الـ slope هو 0.5 — يعني $w$ هو الـ slope.
- $w = 0.5$ و$b = 1$: $f(x) = 0.5x + 1$. بيقطع المحور الرأسي عند $b = 1$؛ وعند $x = 2$ التنبؤ 2. والـ slope لسه 0.5.

يعني: **$w$ = الـ slope، و$b$ = الـ y-intercept.** الهدف تختار $w$ و$b$ بحيث الخط يعدي قريب من نقط التدريب.

## بناء الـ cost function

لمثال التدريب $i$، التنبؤ هو $\hat{y}^{(i)} = f(x^{(i)}) = wx^{(i)} + b$، والـ **error** هو $\hat{y}^{(i)} - y^{(i)}$. ربّعه، واجمع على كل الـ $m$ أمثلة، وخد المتوسط. بالاتفاق بنقسم على $2m$ بدل $m$ — الـ 2 الزيادة بس بتخلي حسابات التفاضل بعدين أنضف؛ والـ cost شغالة في الحالتين.

$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)^2$$

دي **squared error cost function**، وهي الأكثر استخداماً بفرق كبير في linear regression وفي مشاكل regression عموماً. القسمة على $m$ معناها إن الـ cost مش بتكبر تلقائياً لمجرد إن الـ training set أكبر.

الخطة: تلاقي $w$ و$b$ اللي بيخلوا $J(w,b)$ أصغر ما يمكن. $J$ صغيرة = تنبؤات قريبة من الـ targets = الخط راكب كويس.

## الكود

```python
import numpy as np

def compute_cost(w, b, x, y):
    m = len(x)
    return np.sum((w * x + b - y) ** 2) / (2 * m)
```

## جرّب بنفسك

1. لو $f(x) = 0.5x + 1$، التنبؤ عند $x = 4$ كام؟ وإيه الـ slope والـ intercept؟
2. ليه بنقسم على $m$ في الـ cost function؟ وليه الـ 2 الزيادة؟

## لينكات

- اللي قبله: [[10 - Linear regression model part 2 - عربي]]
- اللي بعده: [[12 - Cost function intuition - عربي]]
