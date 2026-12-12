# Neural Network with Softmax output

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 8 من 15 (9 دقايق) — النسخة الإنجليزي: [[08 - Neural Network with Softmax output]]

## Softmax كطبقة خرج

لـ 10 أرقام، بدّل طبقة الخرج من 1 unit لـ **10 units بـ softmax activation**. الـ hidden layers بتحسب $\vec{a}^{[1]}, \vec{a}^{[2]}$ زي قبل كده (دلوقتي عادة ReLU). طبقة الخرج بتحسب، لـ $j=1,\dots,10$:

$$z^{[3]}_j = \vec{w}^{[3]}_j\cdot\vec{a}^{[2]} + b^{[3]}_j, \qquad a^{[3]}_j = \frac{e^{z^{[3]}_j}}{\sum_{k=1}^{10} e^{z^{[3]}_k}}$$

خاصية غريبة: عكس sigmoid/ReLU/linear، حيث $a_j$ بيعتمد على $z_j$ بس، كل softmax activation بيعتمد على **كل** الـ $z$ مرة واحدة — ده اللي بيخلي مجموعهم 1.

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=10, activation="softmax"),
])
model.compile(loss=SparseCategoricalCrossentropy())
model.fit(X, y, epochs=100)
```

اسم الـ loss: **categorical** لأن $y$ فئة، و**sparse** لأن كل مثال ليه فئة واحدة بالظبط (الرقم عمره ما بيبقى 2 و7 مع بعض).

> [!warning] بيشتغل، بس متستخدمش النسخة دي
> الكود صح، بس الفيديو الجاي بيوري الشكل الموصى بيه (`from_logits=True`) اللي بيحسب نفس الحاجة بخطأ تقريب رقمي أقل.

## جرّب بنفسك

1. ليه كل softmax activation بيعتمد على كل الـ $z$؟
2. "sparse" و"categorical" كل واحدة بتشير لإيه؟

## لينكات

- اللي قبله: [[07 - Softmax - عربي]]
- اللي بعده: [[09 - Improved implementation of softmax - عربي]]
