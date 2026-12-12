# 02 - Evaluating a model

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 2 من 17 (8 دقايق) — النسخة الإنجليزي: [[02 - Evaluating a model]]

## ليه الرسم مش كفاية

لو عملت fit لـ polynomial من الدرجة الرابعة (features هي $x, x^2, x^3, x^4$) على 5 نقط لأسعار بيوت، ممكن يعدي تقريباً بالظبط على الـ training data، بس المنحنى المتعرج هيعمم وحش على بيوت جديدة. بـ feature واحدة تقدر ترسم $f$ وتشوف المشكلة. بس بـ features زي المساحة وعدد الأوض والأدوار والعمر ($x_1$ لحد $x_4$)، مش هتعرف ترسم دالة بأربعة أبعاد. محتاجين طريقة منظمة نقيّم بيها الموديل.

## تقسيمة train/test

قسّم الـ data بدل ما تدرّب على كلها: حوالي 70% training set و30% test set (و80/20 شائعة برضه). بـ 10 أمثلة ده يعني 7 training و3 test. الرموز: أمثلة الـ training هي $(x^{(1)},y^{(1)}),\dots,(x^{(m_{train})},y^{(m_{train})})$، وأمثلة الـ test هي $(x^{(1)}_{test},y^{(1)}_{test}),\dots,(x^{(m_{test})}_{test},y^{(m_{test})}_{test})$.

درّب بتصغير الـ cost المعتادة، squared error زائد regularization:

$$J(\vec{w},b)=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}\big(f_{\vec{w},b}(x^{(i)})-y^{(i)}\big)^2+\frac{\lambda}{2m_{train}}\sum_j w_j^2$$

وبعدين قيس الأخطاء من غير حد الـ regularization:

$$J_{test}(\vec{w},b)=\frac{1}{2m_{test}}\sum_{i=1}^{m_{test}}\big(f_{\vec{w},b}(x^{(i)}_{test})-y^{(i)}_{test}\big)^2$$

$$J_{train}(\vec{w},b)=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}\big(f_{\vec{w},b}(x^{(i)})-y^{(i)}\big)^2$$

لـ polynomial المتعرج، $J_{train}\approx 0$ بس $J_{test}$ عالي: حفظ بيوت الـ training وبيعمل وحش على بيوت ما شافهاش. الفجوة دي بالظبط هي اللي الـ test set بيكشفها.

الرسم اللي تحت بيوري إزاي موديل ممكن يظبط على نقط الـ training ويغلط كتير في نقط الـ test.

![](../Charts/chart-model-evaluation.png)

## الـ classification

نفس الفكرة. في logistic regression (مثلاً أرقام مكتوبة بخط الإيد 0 ضد 1)، ممكن $J_{test}$ و$J_{train}$ يكونوا متوسط logistic loss على كل مجموعة. بس التعريف الأشهر في classification هو ببساطة نسبة اللي اتصنفوا غلط. اتوقع $\hat{y}=1$ لو $f(x)\ge 0.5$، وغير كده $\hat{y}=0$، وبعدين:

$$J_{test}=\text{نسبة الـ test set اللي فيها }\hat{y}\ne y, \qquad J_{train}=\text{نسبة الـ training set اللي فيها }\hat{y}\ne y$$

يعني للأرقام، $J_{test}$ هي نسبة أرقام الـ test اللي الـ 0 فيها اتقال عليه 1 أو الـ 1 اتقال عليه 0.

التقسيمة دي بتدي قياس صادق للأداء، وبتعديل واحد (الفيديو الجاي) بتخلي algorithm يختار تلقائياً بين موديلات، زي خط مستقيم ضد polynomial من الدرجة التانية أو التالتة أو الرابعة.

## جرّب بنفسك

1. عندك 100 مثال وبتستخدم تقسيمة 70/30. $m_{train}$ و$m_{test}$ كام؟ ولو 6 أمثلة test اتصنفوا غلط، $J_{test}$ ككسر تبقى كام؟
2. موديل عنده $J_{train}\approx 0$ و$J_{test}$ كبير. بكلام بسيط، إيه اللي حصل غلط؟

## لينكات

- اللي قبله: [[01 - Deciding what to try next - عربي]]
- اللي بعده: [[03 - Model selection and training cross validation test sets - عربي]]
