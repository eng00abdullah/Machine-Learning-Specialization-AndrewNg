# الـ Supervised learning part 2

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 5 من 20 (7 دقايق) — النسخة الإنجليزي: [[05 - Supervised learning part 2]]

## الـ classification يعني التنبؤ بـ categories

النوع الأساسي التاني من supervised learning هو **classification**: التنبؤ بواحد من عدد صغير من الـ outputs الممكنة، اسمها classes أو categories.

مثال: اكتشاف سرطان الثدي. الورم إما benign (حميد، مش سرطاني، label 0) أو malignant (خبيث، سرطاني، label 1). ارسم حجم الورم قدام الـ label: المحور الرأسي بياخد قيمتين بس 0 و1. مريض جديد جاي بورم بحجم معين — حميد ولا خبيث؟

المجموعة الصغيرة المحدودة دي من الـ outputs هي اللي بتخليه classification، على عكس regression اللي أي رقم في النص (0.5 أو 1.7...) ممكن فيه.

## أكتر من classين

الـ classification مش محدود باتنين outputs. لو الورم الخبيث ممكن يكون سرطان نوع 1 أو نوع 2، يبقى عندنا 3 categories ممكنة: 0 و1 و2. والـ categories مش لازم تكون أرقام أصلاً — قطة ولا كلب في صورة، حميد ولا خبيث. وكلمتين "output classes" و"output categories" معناهم واحد.

## أكتر من input واحد

زوّد عمر المريض كـ input تاني. دلوقتي الأمثلة الحميدة دواير والخبيثة علامات X على رسم ثنائي الأبعاد (حجم الورم، العمر)، والـ learning algorithm بيلاقي **boundary line** يفصل بينهم. المريض الجديد اللي تحت الخط غالباً حميد.

المشاكل الحقيقية بتستخدم inputs أكتر بكتير: صحاب Ng اللي شغالين على اكتشاف سرطان الثدي بيستخدموا كمان سمك التكتل، وتجانس حجم الخلية، وتجانس شكل الخلية، وحاجات تانية.

اتنين inputs واتنين categories والحد اللي الـ algorithm بيتعلمه:

![](../Charts/chart-classification.png)

## ملخص

- Regression: التنبؤ برقم من احتمالات لا نهائية (أسعار البيوت).
- Classification: التنبؤ بـ category من مجموعة صغيرة (حميد/خبيث، قطة/كلب).

## جرّب بنفسك

1. موديل بيتنبأ الإيميل spam ولا promotion ولا social. ده regression ولا classification؟ وكام class؟
2. في مثال الورم، الـ boundary line بيعمل إيه، وإيه اللي بيحصل لما الـ inputs تزيد؟

## لينكات

- اللي قبله: [[04 - Supervised learning part 1 - عربي]]
- اللي بعده: [[06 - Unsupervised learning part 1 - عربي]]
