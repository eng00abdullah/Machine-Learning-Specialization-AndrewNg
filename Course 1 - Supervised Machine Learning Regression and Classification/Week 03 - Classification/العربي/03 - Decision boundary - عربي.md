# الـ Decision boundary

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 3: Classification
الفيديو 3 من 8 (8 دقايق) — النسخة الإنجليزي: [[03 - Decision boundary]]

## من الاحتمالية لتنبؤ فعلي

تذكير: $z = \vec{w} \cdot \vec{x} + b$، وبعدين $f(\vec{x}) = g(z) = \dfrac{1}{1 + e^{-z}}$، وتتقرأ $P(y = 1 \mid \vec{x})$. عشان تطلع كلاس فعلي، اختار threshold — الاختيار الشائع 0.5:

- $f(\vec{x}) \geq 0.5$ ← اتنبأ $\hat{y} = 1$
- $f(\vec{x}) < 0.5$ ← اتنبأ $\hat{y} = 0$

دلوقتي سلسلة التكافؤات المهمة. $f(\vec{x}) \geq 0.5$ بالظبط لما $g(z) \geq 0.5$، ومن شكل الـ sigmoid ده بالظبط لما $z \geq 0$. فـ:

$$\hat{y} = 1 \iff \vec{w} \cdot \vec{x} + b \geq 0, \qquad \hat{y} = 0 \iff \vec{w} \cdot \vec{x} + b < 0$$

## خط الـ boundary

بـ featureين، $z = w_1 x_1 + w_2 x_2 + b$. مجموعة النقط اللي عندها $z = 0$ هي **decision boundary** — المكان اللي الموديل فيه محايد بين الكلاسين. مثال الفيديو: $w_1 = 1$ و$w_2 = 1$ و$b = -3$. الـ boundary هو $x_1 + x_2 - 3 = 0$، يعني الخط $x_1 + x_2 = 3$. النقط على يمين الخط بتتنبأ 1، واللي على شماله بتتنبأ 0. Parameters مختلفة، خط مختلف.

الرسم ده بيرسم الـ boundary ده بالظبط، الأمثلة الـ positive صلبان حمرا والـ negative دواير زرقا:

![](../Charts/chart-decision-boundary.png)

## الـ polynomial features بتحني الـ boundary

زي polynomial regression الأسبوع اللي فات، تقدر تدخل polynomial features في logistic regression. بـ $z = w_1 x_1^2 + w_2 x_2^2 + b$ وparameters $w_1 = w_2 = 1$ و$b = -1$، الـ boundary اللي هو $z = 0$ بيبقى $x_1^2 + x_2^2 = 1$ — دايرة. بره الدايرة اتنبأ 1، وجواها اتنبأ 0:

![](../Charts/chart-circle-boundary.png)

حدود أعلى ($z = w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2 + b$) بتدي boundaries أعقد: ellipses، أو أشكال مقفولة غير منتظمة تتنبأ 1 جواها و0 براها. فـ logistic regression يقدر يركب على بيانات معقدة فعلاً — طول ما دخلت الـ polynomial features. بالـ features الأصلية بس $x_1, x_2, \dots$ الـ decision boundary دايماً خط مستقيم.

اللي جاي: إزاي تدرب ده فعلياً — الـ cost function، وبعدين gradient descent.

## جرّب بنفسك

1. بـ $w_1 = 1$ و$w_2 = 1$ و$b = -3$، الموديل بيتنبأ بإيه عند $(x_1, x_2) = (1, 1)$ وعند $(2, 2)$؟ و$f(\vec{x})$ تقريباً فوق ولا تحت 0.5 في كل حالة؟
2. ليه الـ decision boundary دايماً خط مستقيم لما تستخدم الـ features الأصلية بس؟

## لينكات

- اللي قبله: [[02 - Logistic regression - عربي]]
- اللي بعده: [[04 - Cost function for logistic regression - عربي]]
