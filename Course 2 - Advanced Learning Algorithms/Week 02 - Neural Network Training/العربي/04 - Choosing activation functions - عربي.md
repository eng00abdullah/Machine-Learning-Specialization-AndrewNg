# Choosing activation functions

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 4 من 15 (7 دقايق) — النسخة الإنجليزي: [[04 - Choosing activation functions]]

## طبقة الخرج: خلي $y$ يقرر

| المسألة | $y$ | Activation الخرج |
|---|---|---|
| Binary classification | 0 أو 1 | sigmoid (بيتنبأ بـ $P(y=1)$) |
| Regression بأي إشارة | موجب أو سالب (مثلاً تغير سعر سهم) | linear |
| Regression غير سالب | $\ge 0$ (مثلاً سعر بيت) | ReLU |

## الـ hidden layers: ReLU هو الافتراضي

ReLU هو الاختيار الشائع جداً في الـ hidden layers النهاردة؛ sigmoid هناك بقى تاريخ mostly. سببين:

1. **أرخص**: $\max(0,z)$ ضد أسّ ومقلوب.
2. **أقل تسطيحاً** (الأهم): sigmoid مسطح من الناحيتين، ReLU من الشمال بس. المناطق المسطحة معناها gradients صغيرة جداً، وده بيبطّأ gradient descent.

الرسم اللي تحت بيقارن كل دالة بتتسطح فين.

![](../Charts/chart-flat-regions.png)

في الكود، الـ hidden layers بتبدّل الكلمة بس:

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=1,  activation="sigmoid"),   # binary output
])
# linear output: activation="linear" ; ReLU output: activation="relu"
```

فيه activations تانية (tanh وLeakyReLU وswish) وأحياناً بتفيد — LeakyReLU أحياناً بيكسب ReLU — بس sigmoid/linear/ReLU بيغطوا أغلب التطبيقات.

## جرّب بنفسك

1. اختار activation خرج لـ: spam ولا لا؛ تغير حرارة بكرة؛ وقت توصيل بالدقايق.
2. ليه التسطيح بيبطّأ التعلم؟

## لينكات

- اللي قبله: [[03 - Alternatives to the sigmoid activation - عربي]]
- اللي بعده: [[05 - Why do we need activation functions - عربي]]
