# الـ Regularized linear regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 14 من 14 (9 دقايق) — النسخة الإنجليزي: [[14 - Regularized linear regression]]

## الـ gradient descent مع الـ cost الجديد

قواعد التحديث شكلها زي ما هي بالظبط. بس المشتقة بالنسبة لـ $w_j$ بتتغير، وبيزيد عليها حد واحد:

$$\frac{\partial}{\partial w_j} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j + \frac{\lambda}{m} w_j$$

$$\frac{\partial}{\partial b} J(\vec{w},b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

مشتقة $b$ متغيرتش، لأن $b$ مش regularized. فالـ gradient descent بيبقى:

$$w_j := w_j - \alpha \left[ \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j + \frac{\lambda}{m} w_j \right] \quad \text{for } j = 1, \dots, n$$

$$b := b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

تحديثات في نفس الوقت، زي دايماً. Vectorized:

```python
err = X @ w + b - y
dj_dw = X.T @ err / m + (lam / m) * w   # extra regularization term
dj_db = np.sum(err) / m                 # b unchanged
w = w - alpha * dj_dw
b = b - alpha * dj_db
```

## الحدس: تصغير حاجة بسيطة كل iteration (اختياري)

رتّب تحديث $w_j$ من جديد:

$$w_j := w_j \left( 1 - \alpha \frac{\lambda}{m} \right) - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x^{(i)}_j$$

الجزء التاني هو التحديث العادي من غير regularization. الجزء الجديد بيضرب $w_j$ في $\left(1 - \alpha \frac{\lambda}{m}\right)$ الأول. لو $\alpha = 0.01$ و$\lambda = 1$ و$m = 50$: $\alpha \lambda / m = 0.0002$، فالعامل $0.9998$، أقل من 1 بحاجة بسيطة. كل iteration بتصغّر $w_j$ حاجة بسيطة قبل التحديث العادي. كده بالظبط الـ regularization بيخلي الـ parameters صغيرين.

التحقق من المشتقة (اختياري): اشتقاق حد الـ regularization $\frac{\lambda}{2m} \sum_j w_j^2$ بالنسبة لـ $w_j$ بيدّي $\frac{\lambda}{2m} \cdot 2 w_j = \frac{\lambda}{m} w_j$، والـ 2 بتختصر، نفس حيلة حد الـ squared error.

الـ regularized linear regression هي طريقتك تتجنب الـ overfitting لما عندك features كتير وداتا تدريب صغيرة نسبياً.

## جرّب بنفسك

1. إيه التغيير الوحيد في الـ gradient descent لما تضيف regularization، وأنهي parameter مبيتلمسش؟
2. لو $\alpha = 0.01$ و$\lambda = 10$ و$m = 50$، $w_j$ بيتصغّر بعامل كام كل iteration قبل التحديث العادي؟

## لينكات

- اللي قبله: [[13 - Cost function with regularization - عربي]]
