# الـ Gradient descent for multiple linear regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 4 من 14 (7 دقايق) — النسخة الإنجليزي: [[04 - Gradient descent for multiple linear regression]]

## تجميع كل حاجة

الموديل والـ cost بـ vector notation:

$$f_{\vec{w},b}(\vec{x}) = \vec{w} \cdot \vec{x} + b, \qquad J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2$$

الـ gradient descent بيحدّث كل parameter، في نفس الوقت، لحد الـ convergence:

$$w_j := w_j - \alpha \frac{\partial}{\partial w_j} J(\vec{w}, b) \quad \text{for } j = 1, \dots, n$$

$$b := b - \alpha \frac{\partial}{\partial b} J(\vec{w}, b)$$

حدود المشتقات شبه حالة الـ feature الواحدة تقريباً. التغيير الوحيد: $x^{(i)}$ بتبقى $x^{(i)}_j$، الـ feature رقم $j$ في المثال رقم $i$:

$$\frac{\partial}{\partial w_j} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j$$

$$\frac{\partial}{\partial b} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

## الكود الـ vectorized

لو $\vec{w}$ والمشتقات NumPy arrays، خطوة gradient descent واحدة بتبقى:

```python
err = X @ w + b - y            # predictions minus targets, all m examples
dj_dw = X.T @ err / m          # derivative for every w_j at once
dj_db = np.sum(err) / m
w = w - alpha * dj_dw          # simultaneous update
b = b - alpha * dj_db
```

هنا `X` هي الـ matrix اللي صفوفها أمثلة التدريب $\vec{x}^{(i)}$.

## ملحوظة جانبية: الـ normal equation

فيه بديل بيحل $\vec{w}$ و$b$ مرة واحدة بالـ linear algebra، اسمه **normal equation**. مش محتاج تفاصيله. بس اعرف:

- بيشتغل مع linear regression بس، مش مع logistic regression ولا neural networks ولا غيرهم.
- بيبقى بطيء لما عدد الـ features $n$ يكبر.
- تقريباً مفيش ممارس بيكتبه بنفسه، بس مكتبة ناضجة ممكن تستخدمه من ورا الكواليس في linear regression بتاعتها. لو حد سألك في interview عن "normal equation"، هي دي.

لما تنفّذ بنفسك، الـ gradient descent هو الأداة الأحسن، وبيتعمم على كل اللي جاي في الـ specialization دي. والـ multiple linear regression غالباً هو أكتر learning algorithm مستخدم في العالم النهاردة.

## جرّب بنفسك

1. إيه الفرق الوحيد بين صيغة المشتقة هنا ونسخة الـ feature الواحدة من الأسبوع الأول؟
2. ليه الـ gradient descent مفضّل على الـ normal equation لما تنفّذ بنفسك؟

## لينكات

- اللي قبله: [[03 - Vectorization part 2 - عربي]]
- اللي بعده: [[05 - Feature scaling part 1 - عربي]]
