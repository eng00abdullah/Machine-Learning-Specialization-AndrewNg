# الـ Gradient descent for linear regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 19 من 20 (6 دقايق) — النسخة الإنجليزي: [[19 - Gradient descent for linear regression]]

## تجميع كل حاجة

موديل linear regression $f(x) = wx + b$، وsquared error cost، وgradient descent. حدود المشتقات بتطلع:

$$\frac{d}{dw} J(w,b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x^{(i)}$$

$$\frac{d}{db} J(w,b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)$$

نفس الشكل؛ مشتقة $w$ فيها عامل $x^{(i)}$ الزيادة. حطهم في قواعد التحديث وكرر لحد الـ convergence، مع تحديث $w$ و$b$ في نفس الوقت:

$$w := w - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x^{(i)}$$

$$b := b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)$$

## الصيغ جاية منين (اختياري)

تفاضل: اشتق $J$؛ والـ 2 من التربيع بتختصر مع الـ 2 في $\frac{1}{2m}$ — وده بالظبط سبب تعريف الـ cost بـ $\frac{1}{2m}$، عشان المشتقة تبقى نضيفة. تقدر تتخطى الاشتقاق خالص ولسه تنفّذ كل حاجة.

## Convex: global minimum واحدة

سطح الحديقة اللي فيه وديان كتير **مش** هو اللي linear regression بيديهولك. الـ squared error cost دايماً طبق — تقنياً function **convex** — فيها **global minimum** واحدة ومفيش local minima تانية. فمع learning rate معقول، الـ gradient descent على linear regression دايماً بيوصل للـ global minimum، من أي نقطة بداية.

## الكود

```python
def gradient_descent(x, y, w, b, alpha, iterations):
    m = len(x)
    for _ in range(iterations):
        err = w * x + b - y
        dj_dw = np.sum(err * x) / m
        dj_db = np.sum(err) / m
        temp_w = w - alpha * dj_dw
        temp_b = b - alpha * dj_db
        w, b = temp_w, temp_b   # simultaneous update
    return w, b
```

## جرّب بنفسك

1. إيه الفرق الوحيد بين صيغتين المشتقة؟
2. ليه linear regression مش بيعاني من local minima؟

## لينكات

- اللي قبله: [[18 - Learning rate - عربي]]
- اللي بعده: [[20 - Running gradient descent - عربي]]
