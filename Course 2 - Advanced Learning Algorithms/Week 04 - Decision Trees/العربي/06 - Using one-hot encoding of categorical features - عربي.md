# Using one-hot encoding of categorical features

الكورس: Advanced Learning Algorithms — الأسبوع 4: Decision Trees
الفيديو 6 من 14 (8 دقايق) — النسخة الإنجليزي: [[06 - Using one-hot encoding of categorical features]]

## Features ليها أكتر من قيمتين

لحد دلوقتي كل feature ليها قيمتين بس. افترض إن ear shape ممكن تبقى pointy أو floppy أو oval — تلات قيم. التقسيم عليها مباشرة هيعمل تلات فروع فرعية. بدل كده، استخدم **one-hot encoding**: استبدل الـ feature الواحدة بتلات features ثنائية جديدة:

- عنده ودان pointy؟ (0/1)
- عنده ودان floppy؟ (0/1)
- عنده ودان oval؟ (0/1)

حيوان ودانه pointy بيبقى $(1, 0, 0)$؛ ودان oval بتبقى $(0, 0, 1)$. الجدول اللي تحت بيوري التشفير لكام مثال.

![](../Charts/chart-one-hot.png)

## القاعدة العامة

لو feature categorical بتاخد $k$ قيمة ممكنة، استبدلها بـ $k$ feature ثنائية، كل واحدة 0 أو 1. في كل صف واحدة بس منهم بـ 1 — الـ "hot" feature — ومن هنا جه الاسم. دلوقتي كل الـ features ثنائية تاني، وخوارزمية الـ decision tree بتاعة الفيديوهات اللي فاتت بتشتغل من غير أي تغيير.

## وبتشتغل للـ neural networks كمان

الـ one-hot encoding مش للأشجار بس. شفّر face shape على إن round = 1 وnot round = 0، والشوارب موجودة = 1 ومش موجودة = 0، وear shape بالتلات one-hot features بتوعها: كده عندك قايمة من 5 أرقام تقدر تدخلها لـ neural network أو logistic regression، اللي بيحتاجوا مدخلات رقمية. أي وقت محتاج تحول features categorical لأرقام، الـ one-hot encoding هي الحيلة القياسية.

## جرّب بنفسك

1. Feature اسمها "color" بتاخد 4 قيم: red وgreen وblue وblack. بتبقى كام one-hot feature، وتشفير مثال blue إيه؟
2. ليه الـ one-hot encoding بيخلي خوارزمية الـ decision tree الموجودة تتعامل مع features متعددة القيم من غير تعديل؟

## لينكات

- اللي قبله: [[05 - Putting it together - عربي]]
- اللي بعده: [[07 - Continuous valued features - عربي]]
