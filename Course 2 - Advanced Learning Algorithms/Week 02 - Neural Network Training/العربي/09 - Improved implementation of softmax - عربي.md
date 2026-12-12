# Improved implementation of softmax

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 9 من 15 (6 دقايق) — النسخة الإنجليزي: [[09 - Improved implementation of softmax]]

## نفس الرياضيات، تقريب أقل

الكمبيوتر بيخزن أرقام floating-point بدقة محدودة، فـ *إزاي* تحسب كمية بيغير خطأ التقريب. حساب $2/10000$ مباشرة دقيق؛ حسابها $(1+\tfrac{1}{10000})-(1-\tfrac{1}{10000})$ بيطلع غلط بسيط.

تنفيذ softmax بتاع الفيديو اللي فات بيصر يحسب الـ activations $a_j$ كخطوة وسيطة، وبعدين $-\log a_y$. لو بدل كده اديت TensorFlow التعبير كله — الـ loss كدالة مباشرة في الـ $z$ — يقدر يعيد ترتيب الحدود ويتجنب قيم $e^{z}$ الكبيرة أوي أو $e^{-z}$ الصغيرة أوي، فيطلع loss أدق.

الكود الموصى بيه: طبقة خرج linear (بتطلع الـ **logits** $z_1,\dots,z_{10}$)، وادمج softmax في الـ loss بـ `from_logits=True`:

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=10, activation="linear"),   # outputs logits z
])
model.compile(loss=SparseCategoricalCrossentropy(from_logits=True))
model.fit(X, y, epochs=100)
```

نفس الكلام لـ logistic regression: خرج linear + `BinaryCrossentropy(from_logits=True)`. هناك التقريب عادة مش ضار، بس شكل الـ logits لسه موصى بيه؛ في softmax بيفرق أكتر.

نتيجتين تفتكرهم:

- الـ model دلوقتي بيطلع logits، مش احتمالات. عشان تجيب احتمالات وقت التنبؤ، طبّق softmax (أو sigmoid) على الخرج بنفسك.
- الكود أقل قابلية للقراءة شوية — لما تشوف `from_logits=True` في كود حد تاني، ده السبب.

## جرّب بنفسك

1. إيه هو الـ logit؟
2. بعد التدريب بـ `from_logits=True`، `model.predict` بيرجع إيه، وإيه الخطوة الزيادة اللي تدي احتمالات؟

## لينكات

- اللي قبله: [[08 - Neural Network with Softmax output - عربي]]
- اللي بعده: [[10 - Classification with multiple outputs - عربي]]
