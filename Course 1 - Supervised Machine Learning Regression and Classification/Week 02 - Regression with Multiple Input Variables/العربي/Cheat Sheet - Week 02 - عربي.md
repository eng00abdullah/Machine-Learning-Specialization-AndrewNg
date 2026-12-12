# Cheat Sheet - Week 02: Regression with Multiple Input Variables

## الـ multiple linear regression

- الـ notation: $x_j$ = الـ feature رقم $j$، و$n$ = عدد الـ features، و$\vec{x}^{(i)}$ = مثال التدريب رقم $i$ كـ vector، و$x^{(i)}_j$ = الـ feature رقم $j$ في المثال رقم $i$. مثال: $\vec{x}^{(2)} = [1416, 3, 2, 40]$، فـ $x^{(2)}_3 = 2$ (الأدوار).
- الموديل: $f_{\vec{w},b}(\vec{x}) = w_1 x_1 + \dots + w_n x_n + b = \vec{w} \cdot \vec{x} + b$. الـ dot product = اضرب كل زوج متقابل واجمعهم. و$b$ رقم واحد، مش vector.
- مثال: $0.1 x_1 + 4 x_2 + 10 x_3 - 2 x_4 + 80$ (السعر بآلاف الدولارات): أساسي 80 ألف، +100 دولار لكل قدم مربع، +4 آلاف لكل أوضة نوم، +10 آلاف لكل دور، -2 ألف لكل سنة عمر.
- Multiple linear regression = features كتير. Univariate = feature واحدة. "Multivariate" حاجة تانية.

## الـ vectorization

- اكتب العمليات على vectors كاملة، مش عنصر عنصر. كود أقصر + أسرع بكتير (hardware متوازي في CPU/GPU ورا NumPy).
- التنبؤ: `f = np.dot(w, x) + b` بدل for loop. Python بيعد من 0: `w[0]` هي $w_1$؛ و`range(n)` بيدّي 0 لـ $n-1$.
- تحديث الـ parameters: `w = w - alpha * d` بيحدّث كل الـ parameters بالتوازي.
- بيفرق أكتر مع $n$ كبيرة وداتا كبيرة: دقايق قدام ساعات.

## الـ gradient descent للـ multiple regression

$$J(\vec{w},b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2$$

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

- التغيير الوحيد عن الـ feature الواحدة: $x^{(i)}$ بتبقى $x^{(i)}_j$. تحديثات في نفس الوقت، زي دايماً.
- الـ normal equation: بيحل $\vec{w}, b$ في خطوة linear algebra واحدة. Linear regression بس، بطيء مع $n$ كبيرة، والمكتبات ممكن تستخدمه من ورا الكواليس. الـ gradient descent بيتعمم؛ نفذه بنفسك.

## الـ feature scaling

- Feature بـ range كبير -> parameter صغير؛ feature بـ range صغير -> parameter كبير. مثال: الحجم 300-2000 بياخد $w_1 = 0.1$؛ أوض النوم 0-5 بتاخد $w_2 = 50$؛ بيت (2000, 5) بيتنبأ $200 + 250 + 50 = 500$ (500 ألف دولار).
- من غير scaling: contour ellipses طويلة رفيعة، الـ gradient descent بيتنطط رايح جاي، بطيء. بعد التحجيم لـ ranges متقاربة: contours مدورة، طريق مباشر.
- القسمة على الـ max: $x_1/2000$ (0.15 لـ 1)، و$x_2/5$ (0 لـ 1).
- Mean normalization: $(x_j - \mu_j)/(\text{max} - \text{min})$. $\mu_1 = 600$: $x_1$ بتبقى -0.18 لـ 0.82. $\mu_2 = 2.3$: $x_2$ بتبقى -0.46 لـ 0.54.
- Z-score: $(x_j - \mu_j)/\sigma_j$. $\sigma_1 = 450$: -0.67 لـ 3.1. $\sigma_2 = 1.4$: -1.6 لـ 1.9.
- استهدف تقريباً -1 لـ +1 لكل feature (مرن: -3 لـ 3، و-0.3 لـ 0.3، و0 لـ 3 كلهم تمام). اعمل rescaling لـ -100 لـ 100، و-0.001 لـ 0.001، وحرارة حوالين 100. تقريباً مفيش ضرر أبداً؛ لو شاكك، اعمل scaling.

## التحقق من الـ convergence واختيار alpha

- الـ learning curve: $J$ قدام عدد الـ iterations. التنفيذ الصح: $J$ بينقص كل iteration، وبعدين يثبت عند الـ convergence (مثلاً بيهدا على 300، ويثبت على 400).
- عدد الـ iterations المطلوب بيختلف: 30، 1,000، 100,000. ارسم المنحنى؛ متخمنش.
- اختبار تلقائي: وقف لما $J$ ينقص بأقل من $\epsilon$ (مثلاً 0.001) في iteration واحدة. اختيار $\epsilon$ صعب؛ الرسم أأمن.
- $J$ طالع نازل: $\alpha$ كبير أوي (بيعدي الـ minimum). $J$ بيزيد دايماً: $\alpha$ كبير أوي أو bug (الكلاسيكي: $+$ بدل $-$ في التحديث).
- Debugging: $\alpha$ صغير جداً لازم ينقص $J$ كل iteration؛ لو لا، فيه bug في الكود.
- اختيار $\alpha$: جرّب قيم كل واحدة ~3 أضعاف اللي قبلها (0.001، 0.003، 0.01، 0.03، 0.1)، ارسم $J$ لكام iteration لكل واحدة، وخد أكبر واحدة لسه بتنقص بسرعة وباستمرار، أو أصغر منها بشوية.

## الـ feature engineering والـ polynomial regression

- Feature engineering: تصميم features جديدة من المعرفة/الحدس بتحويل أو دمج الأصليين. مثال: $x_3 = x_1 \times x_2$ (الـ frontage في العمق = مساحة الأرض)، والموديل $w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ بيخلي الداتا تقرر أنهي أهم.
- Polynomial regression: الـ features قوى. Quadratic $x, x^2$ بيركب على أسعار بتهدا بس بينزل تاني في الآخر. Cubic $x, x^2, x^3$ بيطلع تاني. $\sqrt{x}$ بيهدا ومبينزلش.
- الـ scaling حاسم: $x$ في 1-1000 يعني $x^2$ في 1-1,000,000 و$x^3$ في 1-1,000,000,000.
- scikit-learn: المكتبة الأساسية، كام سطر كود، بس نفذ بنفسك الأول عشان متبقاش black box.

## الـ overfitting والـ underfitting

- Underfit = high bias: features قليلة أوي / بسيط أوي، بيفوّت النمط، وحش حتى على داتا التدريب. (Bias تقني، مختلف عن الـ bias ضد مجموعات.)
- Just right: راكب كويس، بيعمم على أمثلة جديدة.
- Overfit = high variance: features كتير أوي، راكب على داتا التدريب كويس زيادة (polynomial درجة رابعة على 5 نقط، $J = 0$، متموّج)، تعميم وحش، والتنبؤات بتتغير كتير لو الداتا اتغيرت حاجة بسيطة.
- نفس الكلام في الـ classification: boundary خط مستقيم (underfit)، شبه ellipse (just right)، boundary ملوي راكب على كل نقطة (overfit).
- معالجة الـ overfitting: 1) داتا تدريب أكتر (الأحسن، مش دايماً ممكن)، 2) features أقل / feature selection (بيرمي معلومات)، 3) regularization (تصغير الـ parameters بلطف، مع الحفاظ على كل الـ features).

## الـ regularization

$$J(\vec{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

- $\lambda$ = regularization parameter، بيقايض بين تركيب الداتا والحفاظ على parameters صغيرين (موديل أبسط وأنعم).
- $\lambda = 0$: overfit. $\lambda$ ضخم ($10^{10}$): $w \approx 0$، و$f(x) \approx b$، خط مسطح، underfit. في النص: just right.
- عاقب كل الـ $w_j$ (متعرفش أنهي features مهمة)؛ متعملش regularization للـ $b$ (الفرق صغير في الحالتين).
- الـ gradient descent: بس $\partial J/\partial w_j$ بيتغير، حد زيادة $+\frac{\lambda}{m} w_j$. تحديث $b$ زي ما هو.
- الحدس: كل iteration بتصغّر $w_j$ الأول بعامل $\left(1 - \alpha \frac{\lambda}{m}\right)$، مثلاً $\alpha = 0.01$ و$\lambda = 1$ و$m = 50$ بيدّي 0.9998، وبعدين التحديث العادي.

## مرجع كود سريع

```python
import numpy as np

def compute_cost(X, y, w, b, lam=0.0):
    m = len(y)
    err = X @ w + b - y
    return np.sum(err ** 2) / (2 * m) + lam * np.sum(w ** 2) / (2 * m)

def gradient_descent(X, y, w, b, alpha, iterations, lam=0.0):
    m = len(y)
    for _ in range(iterations):
        err = X @ w + b - y
        dj_dw = X.T @ err / m + (lam / m) * w   # regularization term
        dj_db = np.sum(err) / m                 # b not regularized
        w = w - alpha * dj_dw                   # simultaneous update
        b = b - alpha * dj_db
    return w, b

# feature scaling (z-score): X_scaled = (X - X.mean(0)) / X.std(0)
# prediction: f = np.dot(w, x) + b
```

## لينكات

- [[01 - Multiple features - عربي]]
- [[02 - Vectorization part 1 - عربي]]
- [[03 - Vectorization part 2 - عربي]]
- [[04 - Gradient descent for multiple linear regression - عربي]]
- [[05 - Feature scaling part 1 - عربي]]
- [[06 - Feature scaling part 2 - عربي]]
- [[07 - Checking gradient descent for convergence - عربي]]
- [[08 - Choosing the learning rate - عربي]]
- [[09 - Feature engineering - عربي]]
- [[10 - Polynomial regression - عربي]]
- [[11 - The problem of overfitting - عربي]]
- [[12 - Addressing overfitting - عربي]]
- [[13 - Cost function with regularization - عربي]]
- [[14 - Regularized linear regression - عربي]]
