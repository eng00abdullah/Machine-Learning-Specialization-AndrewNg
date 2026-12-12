# Forward prop in a single layer

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 11 من 17 (8 دقايق) — النسخة الإنجليزي: [[11 - Forward prop in a single layer]]

## تنفيذها بنفسك

إزاي تنفذ forward propagation من الصفر في Python؟ غير الحدس عن TensorFlow/PyTorch بيعملوا إيه تحت الغطا، ممكن يوم حد يبني framework أحسن — وهيحتاج ده بالظبط. الكود بيظهر تاني في الـ labs؛ الهدف هنا تقدر تقراه وتفهمه، مش تحفظ كل سطر.

بنستخدم network تحميص القهوة (2 مدخل ← 3 hidden units ← مخرج واحد) و**1D arrays** لكل الـ vectors والـ parameters (أقواس مربعة مفردة)، عكس matrices الـ TensorFlow الـ 2D.

## اتفاقية التسمية في الكود

الـ superscripts والـ subscripts بيبقوا underscores: ‏$a^{[1]}_1$ بتتكتب `a1_1`، و$\vec{w}^{[2]}_1$ بتتكتب `w2_1`، و$b^{[1]}_2$ بتتكتب `b1_2`. الرقم الأول هو الـ layer، والتاني هو الـ unit.

## Neuron بـ neuron

لمدخل القهوة $\vec{x} = [200, 17]$، parameters layer 1 هي $\vec{w}^{[1]}_1 = [1, -2]$ و$b^{[1]}_1 = -1$؛ و$\vec{w}^{[1]}_2 = [-3, 4]$ و$b^{[1]}_2 = 1$؛ و$\vec{w}^{[1]}_3 = [5, -6]$ و$b^{[1]}_3 = 2$. كل unit بيحسب $z = \vec{w} \cdot \vec{x} + b$، بعدين $a = g(z)$:

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([200.0, 17.0])

w1_1 = np.array([1.0, -2.0]);  b1_1 = -1.0
z1_1 = np.dot(w1_1, x) + b1_1     # 165
a1_1 = sigmoid(z1_1)              # ~1

w1_2 = np.array([-3.0, 4.0]);  b1_2 = 1.0
z1_2 = np.dot(w1_2, x) + b1_2     # -531
a1_2 = sigmoid(z1_2)              # ~0

w1_3 = np.array([5.0, -6.0]);  b1_3 = 2.0
z1_3 = np.dot(w1_3, x) + b1_3     # 900
a1_3 = sigmoid(z1_3)              # ~1

a1 = np.array([a1_1, a1_2, a1_3])  # [1, 0, 1]
```

(قيم $z$ ‏165 و-531 و900 والـ activations ‏1 و0 و1 مؤكدة في الفيديوهات الاختيارية 14 و17؛ و`week01_code.py` بيطلعها بالظبط.)

بعدين layer 2 بنفس الطريقة: $z = \vec{w}^{[2]}_1 \cdot \vec{a}^{[1]} + b^{[2]}_1$، و$a^{[2]}_1 = g(z)$. ده كل الـ forward prop بـ Python وNumPy بس.

## مشكلة الأسلوب ده

بيشتغل، بس كل neuron مكتوب صراحة بسطوره الخاصة. في network أكبر ده بيبقى غير قابل للإدارة. الفيديو الجاي: function عامة اسمها `dense` بتتعامل مع أي layer، بدل كتابة كل neuron صراحة.

## جرّب بنفسك

1. اسم المتغير `w2_1` معناه إيه من ناحية الـ layers والـ units؟
2. ليه كتابة كل neuron صراحة أسلوب وحش للـ networks الكبيرة؟

## لينكات

- اللي قبله: [[10 - Building a neural network - عربي]]
- اللي بعده: [[12 - General implementation of forward propagation - عربي]]
