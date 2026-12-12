# الـ Addressing overfitting

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 12 من 14 (10 دقايق) — النسخة الإنجليزي: [[12 - Addressing overfitting]]

## تلات طرق لمحاربة الـ overfitting

**1. اجمع داتا تدريب أكتر.** الأداة رقم واحد ضد الـ overfitting. بأمثلة أكتر، حتى الـ polynomial عالي الدرجة بيتعلم function أقل تموّجاً. بس مش دايماً اختيار متاح: ممكن يكون عدد البيوت اللي اتباعت في المكان ده محدود.

**2. استخدم features أقل (feature selection).** شيل بعض الـ polynomial features، أو، لو عندك 100 feature للبيت (الحجم، أوض النوم، الأدوار، العمر، دخل الحي، المسافة لأقرب كافيه، ...) وداتا مش كفاية، خلي بس الجزء الأنفع، مثلاً الحجم وأوض النوم والعمر. اختيار الجزء بالحدس طريقة؛ وCourse 2 بيوري algorithms بتختار تلقائياً. العيب: بترمي معلومات، لأن ممكن الـ 100 feature كلهم يكونوا مفيدين فعلاً.

**3. Regularization.** صغّر قيم الـ parameters بدل ما تحذف features. تصفير parameter هو نفسه إلغاء الـ feature بتاعته، وده قاسي. الـ regularization ألطف: شجّع الـ algorithm يخلي $w_1, w_2, w_3, w_4$ صغيرين من غير ما يجبرهم يبقوا صفر بالظبط. حتى مع polynomial عالي الدرجة، parameters أصغر بيدّوا منحنى راكب أحسن بكتير. بتخلي كل الـ features، بس ولا واحدة ليها تأثير كبير زيادة عن اللزوم.

بالاتفاق، بنعمل regularization للـ $w_1$ لحد $w_n$ بس مش للـ $b$. سواء عملت regularization للـ $b$ كمان ولا لا، الفرق عملياً صغير جداً.

Ng بيستخدم الـ regularization على طول، بما فيه الـ neural networks بعدين في الـ specialization. الفيديو اللي جاي بيخليه دقيق بـ cost function معدلة.

## جرّب بنفسك

1. عندك 100 feature وداتا قليلة جداً، ومش قادر تجيب داتا أكتر. إيه الاختيارين اللي فاضلين، وإيه عيب واحد منهم؟
2. ليه الـ regularization بيوصف إنه ألطف من الـ feature selection؟

## لينكات

- اللي قبله: [[11 - The problem of overfitting - عربي]]
- اللي بعده: [[13 - Cost function with regularization - عربي]]
