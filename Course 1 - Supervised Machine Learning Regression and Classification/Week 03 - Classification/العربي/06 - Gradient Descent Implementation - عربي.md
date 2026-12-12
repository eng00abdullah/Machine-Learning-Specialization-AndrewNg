# الـ Gradient Descent Implementation

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 3: Classification
الفيديو 6 من 8 (8 دقايق) — النسخة الإنجليزي: [[06 - Gradient Descent Implementation]]

## نفس قاعدة التحديث، derivatives جديدة

الهدف: لاقي $\vec{w}, b$ اللي بيقللوا logistic cost $J(\vec{w}, b)$، وبعدين استخدم الموديل على مرضى جداد. Gradient descent بيحدّث كل parameter زي قبل كده، بتحديثات متزامنة (احسب كل الطرف اليمين من القيم القديمة، وبعدين اكتب فوق الكل):

$$w_j := w_j - \alpha \frac{\partial}{\partial w_j} J(\vec{w}, b), \qquad b := b - \alpha \frac{\partial}{\partial b} J(\vec{w}, b)$$

تطبيق التفاضل على cost الفيديو اللي فات بيدي الـ derivatives:

$$\frac{\partial}{\partial w_j} J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}, \qquad \frac{\partial}{\partial b} J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right)$$

حيث $x_j^{(i)}$ هي feature رقم $j$ في training example رقم $i$.

## استنى — دي مطابقة لـ linear regression؟

معادلات التحديث شكلها بالظبط زي gradient descent بتاع linear regression. الفرق مستخبي جوه $f$: في linear regression $f(\vec{x}) = \vec{w} \cdot \vec{x} + b$، وهنا $f(\vec{x}) = g(\vec{w} \cdot \vec{x} + b)$ بالـ sigmoid. تحديثات شكلها واحد، algorithm مختلف تماماً.

## نقط عملية منتقلة من قبل كده

- **مراقبة الـ convergence**: زي linear regression — ارسم $J$ قدام الـ iterations واتأكد إنها بتقل وبتثبت.
- **Vectorization**: تحديث الـ parameters واحد واحد بيشتغل، بس التنفيذ الـ vectorized (زي linear regression) أسرع بكتير. الـ optional labs فيها الكود.
- **Feature scaling**: تظبيط الـ features على ranges شبه بعض (قول $-1$ لـ $+1$) بيسرّع gradient descent في logistic regression زي ما عمل في linear regression بالظبط.
- **scikit-learn**: optional lab قصير بيوري تدريب logistic regression بمكتبة scikit-learn، اللي ممارسين كتير بيستخدموها يومياً. ملف `week03_code.py` بتاعنا بيعمل الاتنين: gradient descent من الصفر، وبعدين scikit-learn على نفس البيانات. على البيانات دي gradient descent (1000 iteration) وصل $J \approx 0.059$ وaccuracy تدريب 96%؛ وscikit-learn وصل 97% — هو بس بيكمل optimization أبعد.

## جرّب بنفسك

1. اكتب تحديث gradient descent لـ $w_1$ كامل، وعلّم على مكان اختباء الـ sigmoid بالظبط.
2. ليه feature scaling بيساعد هنا لنفس السبب اللي ساعد بيه linear regression؟

## لينكات

- اللي قبله: [[05 - Simplified Cost Function for Logistic Regression - عربي]]
- اللي بعده: [[07 - Regularized logistic regression - عربي]]
