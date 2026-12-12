# Building a neural network

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 10 من 17 (8 دقايق) — النسخة الإنجليزي: [[10 - Building a neural network]]

## طريقة Sequential

لحد دلوقتي الـ forward prop كان صريح: اعمل layer 1، احسب `a1`، اعمل layer 2، احسب `a2`. TensorFlow بيقدم طريقة أبسط: قوله يربط الـ layers ورا بعض في network بـ **`Sequential`**:

```python
model = Sequential([
    Dense(units=3, activation="sigmoid"),
    Dense(units=1, activation="sigmoid"),
])
```

بالاتفاق مش بتسند الـ layers لمتغيرات `layer_1` و`layer_2` الأول — بتحط layers الـ `Dense` جوه `Sequential` على طول. ده شكل كود TensorFlow بتاع الناس عادة.

## التدريب والتنبؤ (نظرة سريعة)

بيانات التدريب متخزنة matrix اسمها `X` (مثلاً 4×2 لأربع أمثلة قهوة) والـ labels ‏`y` عبارة عن 1D array (مثلاً `[1, 0, 0, 1]`):

```python
model.compile(...)     # details next week
model.fit(X, y)        # train the network on the data
model.predict(X_new)   # forward prop / inference on a new example
```

- `model.fit(X, y)` بيدرّب الـ layers المربوطة ورا بعض على الـ data.
- `model.predict(X_new)` بيعمل forward propagation مكانك ويطلع $a^{[2]}$ — مش محتاج تعدي الـ activations layer بـ layer بنفسك.
- `model.compile` بياخد parameters هتتشرح الأسبوع الجاي؛ متقلقش منها دلوقتي.

Network الأرقام نفس النمط بتلات layers:

```python
model = Sequential([
    Dense(units=25, activation="sigmoid"),
    Dense(units=15, activation="sigmoid"),
    Dense(units=1, activation="sigmoid"),
])
model.compile(...)
model.fit(X, y)
model.predict(X_new)
```

ده تقريباً كل الكود اللازم لتدريب neural network وتشغيل inference عليها في TensorFlow.

## اعرف اللي بيحصل تحت الغطا

خمس سطور كود يبنوا network على أحدث طراز ممكن يخلوك تتساءل انت عملت إيه أصلاً. استخدام مكتبات متقدمة بكفاءة مهارة حقيقية تاخدها من التخصص ده — بس لازم تعرف الكود بيعمل إيه تحت الغطا كمان. أغلب مهندسين الـ ML مش بينفذوا forward propagation بإيديهم كتير؛ بيستخدموا TensorFlow أو PyTorch. ومع ذلك، فهم الداخليات بيساعدك في الـ debugging لما حاجة تبوظ أو تبقى بطيئة أو تدي نتايج غريبة — والحاجات غالباً مش بتشتغل من أول مرة.

فالفيديوهات الجاية بتنفذ forward propagation من الصفر في Python/NumPy.

## جرّب بنفسك

1. `Sequential` بيعمل إيه، وأسلوب الكود بيختلف إزاي عن النسخة الصريحة layer بـ layer؟
2. أنهي call بيدرّب الـ model، وأنهي call بيشغّل inference على مثال جديد؟

## لينكات

- اللي قبله: [[09 - Data in TensorFlow - عربي]]
- اللي بعده: [[11 - Forward prop in a single layer - عربي]]
