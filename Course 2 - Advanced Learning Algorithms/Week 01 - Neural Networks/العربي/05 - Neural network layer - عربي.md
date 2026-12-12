# Neural network layer

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 5 من 17 (12 دقيقة) — النسخة الإنجليزي: [[05 - Neural network layer]]

## حجر البناء

الـ layer من الـ neurons هي حجر البناء الأساسي لأغلب الـ neural networks الحديثة. اتعلم تبني layer واحدة، وتقدر تكدس layers في network كبيرة. هنقرّب من network الـ demand prediction: ‏4 features مدخلة ← hidden layer فيها 3 neurons ← output layer فيها neuron واحد.

## حساب الـ hidden layer

كل neuron من التلاتة وحدة logistic regression صغيرة ليها parameters ‏$w$ و$b$ بتوعها. الـ neuron الأول parameters بتاعته $\vec{w}_1, b_1$ وبيحسب

$$a_1 = g(\vec{w}_1 \cdot \vec{x} + b_1), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

حيث $z = \vec{w}_1 \cdot \vec{x} + b_1$ هي كمية الـ logistic regression المألوفة و$g$ هي دالة الـ sigmoid. قول $a_1 = 0.3$ — احتمال 0.3 إن التيشرت يتصور إنه في المتناول جداً. وبالمثل:

$$a_2 = g(\vec{w}_2 \cdot \vec{x} + b_2) = 0.7 \quad\text{(awareness)}, \qquad a_3 = g(\vec{w}_3 \cdot \vec{x} + b_3) = 0.2 \quad\text{(perceived quality)}$$

التلات أرقام بيعملوا activation vector ‏$\vec{a} = [0.3,\ 0.7,\ 0.2]$، بيعدي للـ output layer.

الرسم ده بيبين الـ sigmoid ‏$g(z)$ وقيم الـ activations بتاعة الفيديو متعلمة عليها.

![](../Charts/chart-sigmoid.png)

## ترميز الـ layers: superscript ‏[l]

مع layers متعددة، رقّمهم: الـ hidden layer هي **layer 1**، والـ output layer هي **layer 2**، والـ input layer أحياناً بتتسمى **layer 0**. (الـ networks الحديثة ممكن يكون فيها عشرات أو حتى مئات الـ layers.) superscript في أقواس مربعة بيعلّم الكمية دي تبع أنهي layer:

- $\vec{a}^{[1]}$ = activation vector اللي layer 1 بتطلعه؛ و$a^{[1]}_1, a^{[1]}_2, a^{[1]}_3$ هي عناصره التلاتة.
- $\vec{w}^{[1]}_1, b^{[1]}_1$ = parameters أول unit في layer 1، وهكذا.

كل ما تشوف $^{[1]}$ معناها "تبع layer 1"؛ و$^{[2]}$ معناها layer 2، وهكذا. الترميز شكله مزحوم في الأول، بس ده كل معناه.

## حساب الـ output layer

مدخل layer 2 هو مخرج layer 1، ‏$\vec{a}^{[1]} = [0.3, 0.7, 0.2]$. بـ neuron واحد بتحسب

$$a^{[2]}_1 = g\left(\vec{w}^{[2]}_1 \cdot \vec{a}^{[1]} + b^{[2]}_1\right)$$

قول النتيجة $0.84$. بـ unit واحدة، المخرج رقم واحد (scalar)، مش vector. اختيارياً، اعمل threshold عند 0.5 لتنبؤ ثنائي: $a^{[2]}_1 > 0.5 \Rightarrow \hat{y} = 1$ (top seller)، غير كده $\hat{y} = 0$ — نفس الـ thresholding بتاع logistic regression في الكورس الأول.

## الخلاصة

كل layer بتاخد vector أرقام، تطبق عليه شوية وحدات logistic regression، وتطلع vector أرقام تاني، بيعدي من layer لـ layer لحد ما الـ output layer الأخيرة تطلع التنبؤ. بعدين اعمل threshold عند 0.5 أو لا، حسب عاوز احتمال ولا إجابة أيوه/لا.

## جرّب بنفسك

1. في $a^{[1]}_2 = 0.7$، الـ superscript والـ subscript كل واحد معناه إيه؟
2. ليه نتيجة الـ output layer رقم واحد في المثال ده بينما نتيجة الـ hidden layer vector؟

## لينكات

- اللي قبله: [[04 - Example Recognizing Images - عربي]]
- اللي بعده: [[06 - More complex neural networks - عربي]]
