# TensorFlow implementation

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 1 من 15 (10 دقايق) — النسخة الإنجليزي: [[01 - TensorFlow implementation]]

## التلات خطوات

الأسبوع اللي فات كان inference بـ network متدربة جاهزة. الأسبوع ده training: تتعلم الـ parameters من الـ data بتاعتك. المثال شغال على الأرقام المكتوبة، 0 ضد 1، بـ 25 unit في أول hidden layer و15 في التانية و1 output unit.

التدريب في TensorFlow تلات خطوات:

```python
model = Sequential([
    Dense(units=25, activation="sigmoid"),
    Dense(units=15, activation="sigmoid"),
    Dense(units=1,  activation="sigmoid"),
])
model.compile(loss=BinaryCrossentropy())
model.fit(X, y, epochs=100)
```

1. **حدد الـ model.** `Sequential` بيربط الـ layers ورا بعض؛ ده بيعرّف إزاي الـ output بيتحسب من الـ input (forward propagation).
2. **Compile بـ loss.** أهم اختيار في `compile` هو الـ loss function — هنا **binary crossentropy**، هتتشرح الفيديو الجاي.
3. **Fit.** `model.fit(X, y)` بيدرّب الـ model بتاع الخطوة الأولى، بالـ loss بتاعة الخطوة التانية، على الـ dataset. و`epochs` هي عدد خطوات خوارزمية التعلم — نفس اختيار "كام خطوة gradient descent" بتاع كورس 1.

هو ده الكود كله فعلاً. باقي الأسبوع فهم الخطوط دي بتعمل إيه، لأن لما التدريب يبوظ، الفهم ده هو اللي بيخليك تعمل debugging بدل التخمين.

## جرّب بنفسك

1. كل خطوة من التلاتة بتحدد إيه؟
2. `epochs=100` معناها إيه؟

## لينكات

- اللي بعده: [[02 - Training Details - عربي]]
