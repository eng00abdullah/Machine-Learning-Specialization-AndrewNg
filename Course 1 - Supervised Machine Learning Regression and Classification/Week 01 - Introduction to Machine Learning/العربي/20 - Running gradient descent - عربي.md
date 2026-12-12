# الـ Running gradient descent

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 20 من 20 (5 دقايق) — النسخة الإنجليزي: [[20 - Running gradient descent]]

## الـ gradient descent شغال

اتفرج على 3 مناظر مع بعض: الخط على الداتا، والنقطة على الـ contour plot، والنقطة على سطح الـ 3D. للعرض، ابدأ بـ $w = -0.1$ و$b = 900$، فـ $f(x) = -0.1x + 900$ (غالباً الاتنين بيبدأوا بصفر؛ البداية دي بتخلي الرحلة باينة).

كل خطوة gradient descent بتحرّك $(w, b)$ شوية لتحت وعلى اليمين على الـ contour plot، والـ cost بتقل مع كل تحديث، والخط بيركب على الداتا أحسن وأحسن، لحد ما يوصل للـ global minimum — fit خط مستقيم كويس نسبياً. وبعدين اتنبأ: بيت 1,250 قدم مربع بيقرا حوالي 250,000 دولار.

المسار على الـ contour plot والـ cost وهي بتنزل كل iteration:

![](../Charts/chart-gd-trajectory.png)

## Batch gradient descent

النسخة دي اسمها **batch gradient descent**: كل خطوة بتبص على **كل** أمثلة التدريب، لأن المشتقة بتجمع من $i = 1$ لـ $m$، الـ batch كلها. (نشرة DeepLearning.AI اللي اسمها "The Batch" متسمية على المفهوم ده.) نسخ تانية من gradient descent بتبص على مجموعات أصغر كل خطوة؛ في linear regression هنا بنستخدم batch.

## ختام الأسبوع

دلوقتي تقدر تنفّذ linear regression بمتغير واحد — أول ML model ليك. الـ optional lab بيراجع الكود، ويرسم الـ cost قدام الـ iterations، ويوريك مسار الـ contour. الـ practice quizzes تستاهل تتعمل وتقدر تعيدها.

الأسبوع الجاي: linear regression بـ features كتير بدل واحدة، وتركيب منحنيات non-linear، ونصايح عملية عشان يشتغل كويس.

## جرّب بنفسك

1. إيه اللي بيخلي الـ gradient descent ده "batch" gradient descent؟
2. في العرض، إيه اللي بيحصل للخط ولـ $J$ مع كل خطوة؟

## لينكات

- اللي قبله: [[19 - Gradient descent for linear regression - عربي]]
