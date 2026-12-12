# Classification with multiple outputs

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 10 من 15 (4 دقايق، اختياري) — النسخة الإنجليزي: [[10 - Classification with multiple outputs]]

## كذا label مرة واحدة (اختياري)

**Multi-label classification** مختلف عن multiclass: input واحد ممكن يشيل كذا label في نفس الوقت. مثال عربية ذاتية: ادي صورة، فيه عربية؟ أتوبيس؟ ماشي؟ الهدف $\vec{y}$ عبارة عن vector، مثلاً $[1, 0, 1]$ = عربية أيوه، أتوبيس لا، ماشي أيوه. قارن بـ multiclass، حيث $y$ رقم واحد (رقم واحد من 10).

طريقتين لبنائه:

1. تلات networks منفصلة (عربيات، أتوبيسات، مشاة) — معقول تماماً.
2. Network واحدة بطبقة خرج 3 units، **sigmoid على كل unit**، لأن دول تلات أسئلة binary مستقلة:

$$\vec{a}^{[3]} = \big[a^{[3]}_1, a^{[3]}_2, a^{[3]}_3\big] = \big[P(\text{car}), P(\text{bus}), P(\text{pedestrian})\big]$$

الرسم اللي تحت بيقارن خرج multiclass أبو label واحد بخرج multi-label.

![](../Charts/chart-multilabel.png)

لاحظ الخرج مش لازم مجموعه 1 — عربية وماشي ممكن يبقوا موجودين مع بعض. دي العلامة الفارقة عن softmax.

## جرّب بنفسك

1. وسم صورة بكل حيوان فيها: multiclass ولا multi-label؟
2. ليه sigmoid هنا مش softmax؟

## لينكات

- اللي قبله: [[09 - Improved implementation of softmax - عربي]]
- اللي بعده: [[11 - Advanced Optimization - عربي]]
