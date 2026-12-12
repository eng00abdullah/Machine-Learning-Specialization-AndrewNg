# Why do we need activation functions

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 5 من 15 (7 دقايق) — النسخة الإنجليزي: [[05 - Why do we need activation functions]]

## Linear في كل حتة = linear regression بس

افترض كل unit بيستخدم linear activation $g(z)=z$. خد أصغر network: input واحد $x$، hidden unit واحد، output unit واحد.

$$a_1 = g(w_1 x + b_1) = w_1 x + b_1$$
$$a_2 = g(w_2 a_1 + b_2) = w_2(w_1 x + b_1) + b_2 = (w_2 w_1)\,x + (w_2 b_1 + b_2)$$

عرّف $w = w_2 w_1$ و$b = w_2 b_1 + b_2$: يبقى $a_2 = wx + b$. الـ network أبو طبقتين هو بالظبط linear regression model. دالة خطية في دالة خطية خطية، فتكديس طبقات linear أكتر مش بيغير حاجة.

الرسم اللي تحت بيوري network خطي متعدد الطبقات بينهار لخط مستقيم واحد.

![](../Charts/chart-linear-collapse.png)

الحالات العامة:

- Hidden layers خطية + خرج خطي = **linear regression**.
- Hidden layers خطية + خرج sigmoid = **logistic regression**: $a^{[4]} = \frac{1}{1+e^{-(\vec{w}\cdot\vec{x}+b)}}$ لقيم ما $\vec{w}, b$.

قاعدة عملية: **متستخدمش linear activation في الـ hidden layers أبداً** — استخدم ReLU. اللاخطية هي نقطة الـ network كلها.

## جرّب بنفسك

1. اعمل الانهيار بتلات طبقات خطية. $w$ و$b$ يبقوا إيه بدلالة parameters الطبقات؟
2. أنهي model بيطلع بـ hidden layers خطية وخرج sigmoid؟

## لينكات

- اللي قبله: [[04 - Choosing activation functions - عربي]]
- اللي بعده: [[06 - Multiclass - عربي]]
