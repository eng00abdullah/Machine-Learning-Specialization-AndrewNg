# الـ Unsupervised learning part 1

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 6 من 20 (8 دقايق) — النسخة الإنجليزي: [[06 - Unsupervised learning part 1]]

## مفيش labels: اكتشف الهيكل بنفسك

في unsupervised learning الداتا بتيجي بـ inputs x بس **من غير output labels y**. محدش بيديك الإجابات الصح. الشغلانة إنك تلاقي هيكل أو نمط في الداتا بنفسك — عشان كده اسمه unsupervised (غير موجّه).

خد داتا الأورام من غير labels حميد/خبيث. الـ unsupervised algorithm ممكن يقرر إن النقط بتكوّن مجموعتين، اتنين **clusters**. تجميع الداتا اللي من غير labels في clusters اسمه **clustering algorithm**.

مجموعتين مستخبيين في داتا من غير labels — الـ clustering بيلاقيهم:

![](../Charts/chart-clustering.png)

## الـ clustering في الحقيقة

- **Google News**: كل يوم بيقرا مئات الآلاف من المقالات ويجمّع القصص المرتبطة ببعض. في مثال Ng، خمس مقالات عن باندا عملاقة ولدت توأم في حديقة حيوان يابانية اتجمعوا مع بعض لأنهم بيشاركوا كلمات زي "panda" و"twin" و"zoo". محدش في Google بيقول للـ algorithm أنهي كلمات مهمة — المواضيع بتتغير كل يوم، فالـ algorithm بيكتشف clusters النهاردة بنفسه.
- **داتا DNA microarray**: كل عمود نشاط جينات شخص واحد، وكل صف جين؛ والألوان بتوضح كل جين نشط قد إيه عند كل شخص. الـ clustering بيجمّع الناس لأنواع (نوع 1 ونوع 2 ونوع 3) من غير ما حد يعرّف الأنواع دي من قبل.
- **Market segmentation**: الشركات بتجمّع قواعد بيانات عملاء ضخمة لشرائح عشان تخدم كل مجموعة أحسن. DeepLearning.AI عملت clustering لمجتمعها ولقت مجموعات دافعها تطوير مهاراتها، أو تطوير كاريرها، أو متابعة جديد الـ AI.

## جرّب بنفسك

1. إيه بالظبط اللي ناقص في الداتا في unsupervised learning مقارنة بـ supervised؟
2. ليه Google News مينفعش تخلي موظفين يجمّعوا المقالات حسب الموضوع كل يوم؟

## لينكات

- اللي قبله: [[05 - Supervised learning part 2 - عربي]]
- اللي بعده: [[07 - Unsupervised learning part 2 - عربي]]
