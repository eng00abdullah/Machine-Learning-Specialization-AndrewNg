# Alternatives to the sigmoid activation

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 3 من 15 (6 دقايق) — النسخة الإنجليزي: [[03 - Alternatives to the sigmoid activation]]

## ليه نبدّل الـ activation؟

Sigmoid بيحبس كل activation في $[0,1]$. في مثال الـ demand، الـ "awareness" مش binary فعلاً — الناس ممكن تبقى واعية شوية، أو أوي، أو الموضوع ينتشر viral. كمية زي دي عاوزة تبقى أي رقم غير سالب، مش متسقفة عند 1. تبديل الـ activation function $g$ هو الطريقة.

التلات اختيارات الشائعة:

$$g(z) = \frac{1}{1+e^{-z}} \quad\text{(sigmoid)}, \qquad g(z) = \max(0, z) \quad\text{(ReLU)}, \qquad g(z) = z \quad\text{(linear)}$$

الرسم اللي تحت بيوري التلات دوال جنب بعض.

![](../Charts/chart-activations.png)

- **ReLU** (rectified linear unit): صفر لما $z<0$، وبعدين خط 45 درجة $g(z)=z$ لما $z\ge 0$. الـ activations ممكن تبقى أي قيمة غير سالبة.
- **Linear**: $g(z)=z$، فـ $a = \vec{w}\cdot\vec{x}+b$ من غير ما يتطبق حاجة. الناس أحياناً بتسميها "مفيش activation function"؛ في الكورس ده اسمها linear activation.
- **Sigmoid**: دالة logistic بتاعة كورس 1، الخرج في $(0,1)$.

وفيه رابعة، **softmax**، جاية بعدين الأسبوع ده لطبقات خرج multiclass. الفيديو الجاي: إزاي تختار بينهم.

## جرّب بنفسك

1. ليه sigmoid مش مناسب لوحدة "awareness"؟
2. قيم activation الـ ReLU ممكن تبقى إيه؟ والـ linear؟

## لينكات

- اللي قبله: [[02 - Training Details - عربي]]
- اللي بعده: [[04 - Choosing activation functions - عربي]]
