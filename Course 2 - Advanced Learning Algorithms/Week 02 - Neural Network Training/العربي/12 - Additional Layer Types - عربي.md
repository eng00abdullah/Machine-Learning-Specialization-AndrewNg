# Additional Layer Types

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 12 من 15 (6 دقايق) — النسخة الإنجليزي: [[12 - Additional Layer Types]]

## بعد الـ dense layers: convolutional layers

كل layer لحد دلوقتي **dense**: كل unit بيشوف كل activations الـ layer اللي قبله. Networks dense بس قوية أصلاً، بس فيه أنواع layers تانية. المثال هنا **convolutional layer**: كل unit بيبص على نافذة محدودة بس من الـ input.

- نسخة الصور: unit بيشوف مستطيل صغير من الـ pixels، واللي بعده مستطيل تاني، وهكذا، بدل ما كل unit يشوف الصورة كلها.
- الفوايد: حساب أسرع، وغالباً data تدريب أقل / أقل عرضة لـ overfitting. (نشرها Yann LeCun.)

مثال EKG (نسخة 1D): إشارة نبض قلب كـ 100 رقم $x_1,\dots,x_{100}$؛ صنّف مرض قلب ولا لا. أول convolutional layer، 9 units، كل واحد بيشوف نافذة 20: unit 1 بيشوف $x_1$–$x_{20}$، unit 2 بيشوف $x_{11}$–$x_{30}$، unit 3 بيشوف $x_{21}$–$x_{40}$، ...، الأخير بيشوف $x_{81}$–$x_{100}$. تاني convolutional layer: 3 units، كل واحد بيشوف 5 من الـ 9 activations ($a_1$–$a_5$، $a_3$–$a_7$، $a_5$–$a_9$). وبعدين sigmoid output unit بيشوف التلاتة.

الرسم اللي تحت بيوري النوافذ المنزلقة لأول EKG convolutional layer.

![](../Charts/chart-conv-windows.png)

اختيارات المعمارية بتتكاثر: حجم النافذة، عدد الـ units في كل layer. كذا convolutional layer = convolutional neural network (CNN). بحث حالي كتير هو اختراع أنواع layers جديدة (transformers وLSTMs وattention) وتركيبها كطوب بناء. ولا حاجة من دي لازمة لواجب الكورس — دي حدس للي الـ networks ممكن تبقاه.

## جرّب بنفسك

1. إيه اللي بيخلي layer convolutional مش dense؟
2. في مثال EKG، كل unit في أول layer بيشوف كام input، والنافذة بتتزحلق قد إيه؟

## لينكات

- اللي قبله: [[11 - Advanced Optimization - عربي]]
- اللي بعده: [[13 - What is a derivative - عربي]]
