# الـ Visualization examples

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 14 من 20 (6 دقايق) — النسخة الإنجليزي: [[14 - Visualization examples]]

## قراءة اختيارات (w, b) من الـ contour plot

كل نقطة على contour plot الـ $J$ هي زوج $(w, b)$، وهو خط على رسم الداتا. أمثلة من الفيديو:

- $w \approx -0.15$ و$b \approx 800$: خط بيقطع المحور الرأسي عند 800 وبـ slope سالب. Fit وحش جداً، والنقطة بعيدة عن أقل نقطة، والـ cost عالية.
- $w = 0$ و$b \approx 360$: خط مسطح $f(x) = 360$. لسه مش حلو، بس أقرب.
- اختيار تاني أبعد عن أقل نقطة من اللي قبله — fit أسوأ تاني.
- اختيار قريب جداً من مركز أصغر ellipse: الخط راكب على الداتا كويس، ومجموع مربعات الأخطاء قريب من أقل قيمة ممكنة على كل الخطوط المستقيمة.

اختيارات $(w, b)$ كمثال على الـ contour plot — الأقرب للمركز يعني خط أحسن:

![](../Charts/chart-contour-examples.png)

## ليه محتاجين algorithm؟

قراءة أحسن $(w, b)$ من contour plot بالعين مش إجراء حقيقي، ومش هينفع مع موديلات معقدة فيها parameters كتير. اللي انت عاوزه algorithm فعّال، مكتوب في كود، يلاقي تلقائياً الـ parameters اللي بتقلل $J$.

الـ algorithm ده هو **gradient descent** — واحد من أهم algorithms الـ machine learning، وبيستخدم في تدريب كل حاجة من linear regression لأكبر موديلات AI. الـ optional lab بيخليك تكليك على الـ contour plot وتشوف الخط المقابل، وتلف سطح الـ 3D.

## جرّب بنفسك

1. نقطة على الـ contour plot بعيدة عن المركز. الخط المقابل ليها شكله إيه على الداتا؟
2. ليه تقدير الـ contour plot بالعين مش طريقة عملية لتركيب الموديلات؟

## لينكات

- اللي قبله: [[13 - Visualizing the cost function - عربي]]
- اللي بعده: [[15 - Gradient descent - عربي]]
