# Training Details

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 2 من 15 (10 دقايق) — النسخة الإنجليزي: [[02 - Training Details]]

## التدريب = نفس تلات خطوات logistic regression

تدريب neural network بيتبع نفس وصفة logistic regression بتاعة كورس 1:

**خطوة 1 — حدد إزاي الـ output بيتحسب.** في logistic regression: $f_{\vec{w},b}(\vec{x}) = g(\vec{w}\cdot\vec{x}+b)$. في الـ network، كود `Sequential` بيحدد المعمارية (25، 15، 1 units، sigmoid) وبالتالي كل الـ parameters $W^{[1]},b^{[1]},W^{[2]},b^{[2]},W^{[3]},b^{[3]}$ وإزاي $a^{[3]} = f(\vec{x})$ بيتحسب منهم.

**خطوة 2 — حدد الـ loss والـ cost.** لأرقام 0/1، الـ loss على مثال واحد هو نفس بتاع logistic regression:

$$\text{loss} = -y\log f(\vec{x}) - (1-y)\log\big(1-f(\vec{x})\big)$$

TensorFlow بيسميه **binary crossentropy**: كلمة crossentropy هي الاسم الإحصائي للدالة، وbinary لأن $y$ صفر أو واحد. والـ cost $J(W,B)$ هو متوسط الـ loss على كل الـ $m$ أمثلة، وحرف $W,B$ الكبير بيجمع parameters كل الـ layers. في regression هتعمل compile بـ squared-error loss، $\tfrac12(f(\vec{x})-y)^2$، يعني `MeanSquaredError`.

> [!note] ملحوظة Keras
> Keras بدأت مكتبة لوحدها وبعدين اندمجت في TensorFlow — عشان كده الـ loss موجود في `tf.keras.losses.BinaryCrossentropy`. محدش بيحفظ الأسامي دي كلها؛ البحث عنها عادي.

**خطوة 3 — صغّر الـ cost.** Gradient descent بيحدّث كل parameter:

$$w^{[l]}_j \leftarrow w^{[l]}_j - \alpha\,\frac{\partial J(W,B)}{\partial w^{[l]}_j}, \qquad b^{[l]}_j \leftarrow b^{[l]}_j - \alpha\,\frac{\partial J(W,B)}{\partial b^{[l]}_j}$$

المشتقات بتتحسب بـ **backpropagation** (فيديوهات اختيارية 13–15)، و`model.fit(X, y, epochs=100)` بيشغّل كل ده. وبعدين الأسبوع ده: Adam، optimizer أسرع من gradient descent العادي.

## ليه مكتبات، وليه تفهم برضه

المكتبات الناضجة (TensorFlow وPyTorch) هي اللي الكل بيبني بيها دلوقتي — زي ما بتنادي مكتبة sorting أو جذر تربيعي بدل ما تكتبها. بس فهم التلات خطوات هو اللي بيخليك تصلّح لما نتيجة المكتبة تبان غلط.

## جرّب بنفسك

1. اربط تلات خطوات التدريب بتلات سطور كود TensorFlow.
2. إيه اللي بيتغير لو المسألة regression بدل binary classification؟

## لينكات

- اللي قبله: [[01 - TensorFlow implementation - عربي]]
- اللي بعده: [[03 - Alternatives to the sigmoid activation - عربي]]
