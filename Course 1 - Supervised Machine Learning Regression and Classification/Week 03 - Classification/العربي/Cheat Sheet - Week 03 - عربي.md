# Cheat Sheet - Week 03: Classification

## أساسيات binary classification

- Classification: الـ $y$ بتاخد واحدة من شوية قيم صغيرين. Binary = كلاسين: 0/1 = false/true = no/yes.
- Negative class = 0 (غياب، زي مش spam). Positive class = 1 (وجود، زي spam). مش حلو ووحش؛ التوزيع فيه حرية.
- أمثلة: spam ولا لا، عملية fraudulent ولا لا، ورم malignant ولا لا.
- Linear regression classifier وحش: بـ threshold 0.5 ممكن يبان تمام، بس مثال واحد بعيد ومتعلم صح بيميل الخط ويحرك decision boundary ويبوظ التنبؤات. Output logistic regression دايماً في $[0, 1]$ وبيتجنب ده. رغم الاسم (تاريخي)، logistic regression للـ classification.

## الـ sigmoid وموديل logistic

$$g(z) = \frac{1}{1 + e^{-z}}, \qquad e \approx 2.7$$

- $z$ كبيرة ← $g(z) \approx 1$. $z$ سالبة جداً ← $g(z) \approx 0$. $g(0) = 0.5$. دايماً بين 0 و1.

$$z = \vec{w} \cdot \vec{x} + b, \qquad f_{\vec{w},b}(\vec{x}) = g(z) = \frac{1}{1 + e^{-(\vec{w} \cdot \vec{x} + b)}}$$

- التفسير: $f(\vec{x}) = P(y = 1 \mid \vec{x})$. Output 0.7 = 70% احتمال $y = 1$، فـ 30% احتمال $y = 0$ (بيجمعوا 1).

## الـ decision boundary

- Threshold 0.5: $\hat{y} = 1$ لو $f(\vec{x}) \geq 0.5$، وغير كده $\hat{y} = 0$.
- $f(\vec{x}) \geq 0.5 \iff g(z) \geq 0.5 \iff z \geq 0$. فاتنبأ 1 بالظبط لما $\vec{w} \cdot \vec{x} + b \geq 0$.
- الـ boundary = مكان $z = 0$. مثال: $w_1 = w_2 = 1$ و$b = -3$ ← خط $x_1 + x_2 = 3$؛ اليمين اتنبأ 1 والشمال 0.
- Polynomial features بتحنيها: $z = x_1^2 + x_2^2 - 1$ ← دايرة $x_1^2 + x_2^2 = 1$، اتنبأ 1 بره و0 جوه. حدود أعلى ← ellipses وأشكال غير منتظمة. Features أصلية بس ← دايماً خط مستقيم.

## الـ cost function

- Squared error + sigmoid = non-convex، local minima كتير. اختيار وحش.
- Loss لكل مثال: $L = -\log(f(\vec{x}))$ لو $y = 1$؛ $L = -\log(1 - f(\vec{x}))$ لو $y = 0$.
  - $y = 1$ و$f = 0.99$ ← loss ≈ 0.01. $f = 0.5$ ← 0.69. $f = 0.1$ ← 2.30. $f \to 0$ ← loss ← ما لا نهاية.
  - $y = 0$ صورة المراية: تنبؤ غلط واثق (0.999) بيُعاقب جامد.
- Loss مبسطة في سطر واحد (بتشتغل لأن $y \in \{0, 1\}$، حد دايماً بيختفي):

$$L(f(\vec{x}), y) = -y \log(f(\vec{x})) - (1 - y) \log(1 - f(\vec{x}))$$

$$J(\vec{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(f(\vec{x}^{(i)})\right) + \left(1 - y^{(i)}\right) \log\left(1 - f(\vec{x}^{(i)})\right) \right]$$

- الـ cost دي convex (طبق ناعم، global minimum واحد) ← gradient descent موثوق. مشتقة من maximum likelihood estimation (التفاصيل مش مطلوبة).

## Gradient descent لـ logistic regression

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

- التحديثات شكلها مطابق لـ linear regression؛ الفرق إن $f$ دلوقتي فيها sigmoid.
- تحديث متزامن، راقب $J$ قدام iterations، vectorize للسرعة، feature scaling بيساعد convergence.
- `LogisticRegression` بتاعة scikit-learn بتعمل ده بدالك؛ الممارسين بيستخدموها يومياً.

## Regularized logistic regression

$$J(\vec{w}, b) = \text{logistic cost} + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

- بيعاقب $w_j$ الكبار؛ بيمنع boundaries الـ overfit من polynomials درجات عالية / features كتير.
- الـ gradient بيكسب حد واحد: $\dfrac{\partial J}{\partial w_j} = \dfrac{1}{m} \sum_i \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)} + \dfrac{\lambda}{m} w_j$. تحديث $b$ زي ما هو (b مش بيحصلها regularization).
- $\lambda$ أكبر ← weights أصغر وboundary أنعم. في week03_code.py: $\lambda$ من 0 لـ 100 بيصغر $|w|$ من 6.85 لـ 0.40.

## المقابلة: Fei-Fei Li (human-centered AI)

- فيزياء ← الذكاء كسؤال north star؛ AI لسه "pre-Newtonian" وصغير، ولسه فيه شغل كتير.
- ImageNet: north star التعرف على الأجسام + حجم البيانات (Caltech 101 حوالي 30 ألف صورة ← ImageNet 22,000 فئة و15 مليون صورة) غلبوا overfitting والـ hand-engineered features.
- Ambient intelligence في الرعاية الصحية: حوالي 250 ألف وفاة أمريكية في السنة من أخطاء طبية؛ حساسات + خصوصية (كاميرات depth، on-device inference، federated learning، differential privacy).
- HAI والسياسات: fairness وخصوصية وتركيز compute؛ NAIR لوصول القطاع العام للـ compute والبيانات.
- AI4ALL: التمثيل في AI — "AI هيغير العالم، مين هيغير AI؟"

## مرجع كود سريع

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_cost(w, b, X, y, lam=0.0):
    f = sigmoid(X @ w + b)
    loss = -y * np.log(f + 1e-15) - (1 - y) * np.log(1 - f + 1e-15)
    return np.mean(loss) + (lam / (2 * len(y))) * np.sum(w ** 2)

def gradient_descent(X, y, w, b, alpha, iterations, lam=0.0):
    m = len(y)
    for _ in range(iterations):
        err = sigmoid(X @ w + b) - y
        dj_dw = (X.T @ err) / m + (lam / m) * w
        dj_db = np.mean(err)
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b
    return w, b

# predict: y_hat = 1 where sigmoid(X @ w + b) >= 0.5
```

## لينكات

- [[01 - Motivations - عربي]]
- [[02 - Logistic regression - عربي]]
- [[03 - Decision boundary - عربي]]
- [[04 - Cost function for logistic regression - عربي]]
- [[05 - Simplified Cost Function for Logistic Regression - عربي]]
- [[06 - Gradient Descent Implementation - عربي]]
- [[07 - Regularized logistic regression - عربي]]
- [[08 - Andrew Ng and Fei-Fei Li on Human-Centered AI - عربي]]
