# Multiclass

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 6 من 15 (6 دقايق) — النسخة الإنجليزي: [[06 - Multiclass]]

## أكتر من labelين

**Multiclass classification**: $y$ بياخد واحدة من عدد صغير من الفئات المنفصلة — أكتر من اتنين. أمثلة:

- أرقام مكتوبة 0–9 لقراءة أكواد بريدية (10 classes).
- المريض عنده أنهي مرض من 3–5 أمراض.
- فحص عيوب بصري: الحباية دي فيها خدش ولا تغير لون ولا كسر؟

في binary classification بتقدّر $P(y=1)$. في أربع classes بتقدّر $P(y=1), P(y=2), P(y=3), P(y=4)$، والـ decision boundary بيقسم مساحة الـ features لأربع مناطق بدل اتنين.

الرسم اللي تحت بيوري dataset بأربع classes وشكل الحدود اللي بتفصلها.

![](../Charts/chart-multiclass.png)

اللي جاي: softmax regression، تعميم logistic regression اللي بيطلع الاحتمالات دي، وبعدين نحطه في طبقة خرج network.

## جرّب بنفسك

1. "أنهي مرض من 5" دي multiclass ولا regression؟ ليه؟
2. Model بـ 10 classes بيطلع كام احتمال، ولازم مجموعهم يبقى إيه؟

## لينكات

- اللي قبله: [[05 - Why do we need activation functions - عربي]]
- اللي بعده: [[07 - Softmax - عربي]]
