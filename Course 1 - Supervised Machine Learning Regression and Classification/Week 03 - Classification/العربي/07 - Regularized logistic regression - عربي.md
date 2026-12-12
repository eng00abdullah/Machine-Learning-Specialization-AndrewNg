# الـ Regularized logistic regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 3: Classification
الفيديو 7 من 8 (6 دقايق) — النسخة الإنجليزي: [[07 - Regularized logistic regression]]

## خطر الـ overfitting

بـ polynomial features من درجات عالية معدية على الـ sigmoid، logistic regression ممكن يرسم decision boundary معقدة زيادة عن اللزوم وتعمل overfit على الـ training set. نفس الخطر بيظهر كل ما تدرب بـ features كتير، polynomial أو غيرها.

## زوّد حد الـ regularization

خد logistic cost وزوّد عليها نفس العقوبة المستخدمة في regularized linear regression:

$$J(\vec{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(f(\vec{x}^{(i)})\right) + \left(1 - y^{(i)}\right) \log\left(1 - f(\vec{x}^{(i)})\right) \right] + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

تقليل دي بيعاقب $w_1, \dots, w_n$ الكبار وبيمنعهم يكبروا زيادة. حتى مع polynomial من درجة عالية وparameters كتير، الـ boundary الناتجة بتفضل معقولة وبتعمم أحسن على أمثلة جديدة.

الرسم ده بيركّب polynomial logistic regression درجة 5 على نفس البيانات بـ regularization ومن غيرها — من غيرها الـ boundary بتلف حوالين نقط فردية؛ وبيها بتفضل ناعمة:

![](../Charts/chart-regularized-boundary.png)

## Gradient descent مع regularization

حاجة واحدة بس بتتغير: الـ derivative بالنسبة لـ $w_j$ بيكسب حد إضافي:

$$\frac{\partial}{\partial w_j} J(\vec{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f(\vec{x}^{(i)}) - y^{(i)} \right) x_j^{(i)} + \frac{\lambda}{m} w_j$$

تحديث $b$ زي ما هو — زي linear regression، بنعمل regularization للـ $w_j$ parameters بس مش لـ $b$. ومرة تانية المعادلات شكلها مطابق لـ regularized linear regression؛ الفرق الوحيد إن $f$ دلوقتي هي الـ sigmoid مطبقة على $z$ بدل الـ linear function.

في `week03_code.py` تقدر تشوف الانكماش مباشرة: كل ما $\lambda$ تروح $0 \to 1 \to 10 \to 100$، الـ weight norm $|w|$ بينزل $6.85 \to 3.20 \to 1.46 \to 0.40$، وaccuracy التدريب بتنزل بهدوء من 96% لـ 94%.

## كلمة أخيرة من Ng

Linear regression زائد logistic regression، لو اتفهموا واتطبقوا كويس، كفاية أصلاً لبناء تطبيقات قيمة جداً — مهندسين كتير في Silicon Valley بيخلقوا قيمة كبيرة بده بالظبط. ومعرفة إمتى وإزاي تقلل overfitting من أهم مهارات العالم الحقيقي. الكورس اللي جاي: neural networks، اللي بتعيد استخدام cost functions وgradient descent وsigmoid functions من الكورس ده.

## جرّب بنفسك

1. في الـ regularized cost، إيه اللي بيحصل للـ boundary لو $\lambda$ ضخمة جداً؟ ولو $\lambda = 0$؟
2. ليه $b$ مش بيحصلها regularization؟

## لينكات

- اللي قبله: [[06 - Gradient Descent Implementation - عربي]]
- اللي بعده: [[08 - Andrew Ng and Fei-Fei Li on Human-Centered AI - عربي]]
