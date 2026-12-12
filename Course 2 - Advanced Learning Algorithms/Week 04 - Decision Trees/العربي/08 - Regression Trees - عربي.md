# Regression Trees

الكورس: Advanced Learning Algorithms — الأسبوع 4: Decision Trees
الفيديو 8 من 14 (10 دقايق، optional) — النسخة الإنجليزي: [[08 - Regression Trees]]

## توقع رقم بدل class

الفيديو الاختياري ده بيعمم الـ decision trees من classification لـ regression. نفس التلات features (ear shape وface shape وwhiskers)، بس دلوقتي الهدف $y$ هو وزن الحيوان — رقم نتوقعه.

## شكل الشجرة

افترض إن التدريب اختار: الـ root بيقسم على ear shape، والشجرتين الفرعيتين بيقسموا على face shape. (التقسيم على نفس الـ feature في الفرعين عادي تماماً.) كل leaf بعدين بتتوقع **متوسط الوزن** بتاع أمثلة التدريب اللي وقعت عندها. مثلاً، الـ leaf بتاعة ودان pointy ووش round فيها أربع حيوانات أوزانهم منهم 7.2 و7.6 و10.2؛ متوسطهم 8.35، فالـ leaf دي بتتوقع 8.35 باوند. والـ leaves التانية بتتوقع 9.2 و17.70 و9.90 باوند.

الرسم اللي تحت بيوري شجرة الـ regression دي مع توقعات الـ leaves بتاعتها.

![](../Charts/chart-regression-tree.png)

الـ prediction بيشتغل زي قبل كده: امشِ مع الـ decision nodes لتحت لحد leaf وطلّع قيمتها.

## اختيار التقسيمات: قلل الـ variance مش الـ entropy

الـ entropy كانت بتقيس عدم نقاء الـ labels؛ في الـ regression بنقيس بدل كده قيم $y$ منتشرة قد إيه، باستخدام **الـ variance**. لتقسيم ear shape: أوزان المجموعة الشمال الـ variance بتاعها 1.47 (مش بتختلف كتير)، والمجموعة اليمين (8.8 و15 و11 و18 و20) الـ variance بتاعها 21.87. المتوسط المرجح للـ variance بعد التقسيم هو $\frac{5}{10}(1.47) + \frac{5}{10}(21.87)$.

زي الـ information gain بالظبط، بنقيس **النقصان في الـ variance** مقارنة بالـ root. الـ variance بتاع الأوزان العشرة كلهم 20.51، فـ:

- Ear shape: النقصان $= 8.84$
- Face shape: النقصان $= 0.64$
- Whiskers: النقصان $= 6.22$

Ear shape بتدي أكبر نقصان، فهي اللي بتتختار عند الـ root — نفس الـ feature زي في الـ classification. بعدين كمل recursively على كل مجموعة، دايماً اختار التقسيم صاحب أكبر نقصان في الـ variance، لحد ما معيار إيقاف يتحقق.

## النمط

شجرة classification: اختار التقسيمات لتقليل الـ entropy، والـ leaves بتتوقع class. شجرة regression: اختار التقسيمات لتقليل الـ variance، والـ leaves بتتوقع متوسط أهداف التدريب بتاعتها. كل حاجة تانية — الـ recursion، معايير الإيقاف، الـ prediction بالمشي لتحت — متطابقة.

## جرّب بنفسك

1. Leaf فيها أوزان تدريب 6 و8 و10 باوند. هتتوقع إيه لمثال جديد يقع عندها؟
2. الـ variance عند الـ root 20.51 وتقسيم مرشح المتوسط المرجح للـ variance بتاعه 14.29. النقصان في الـ variance كام، وبيقارن إزاي بـ 8.84 بتاعة ear shape؟

## لينكات

- اللي قبله: [[07 - Continuous valued features - عربي]]
- اللي بعده: [[09 - Using multiple decision trees - عربي]]
