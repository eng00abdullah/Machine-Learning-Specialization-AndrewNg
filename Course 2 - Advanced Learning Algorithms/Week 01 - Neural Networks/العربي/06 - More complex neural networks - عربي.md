# More complex neural networks

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 6 من 17 (9 دقايق) — النسخة الإنجليزي: [[06 - More complex neural networks]]

## عدّ الـ layers

المثال دلوقتي فيه layers ‏1 و2 و3 كـ hidden layers وlayer 4 هي الـ output layer، والمدخل layer 0. بالاتفاق، لما نقول network "فيها أربع layers"، بنعد الـ hidden layers زائد الـ output layer — **مش** الـ input layer.

## قرّب من layer 3

Layer 3 بتاخد $\vec{a}^{[2]}$ (اللي layer 2 حسبتها) وتطلع $\vec{a}^{[3]}$. لو فيها تلات units بـ parameters ‏$(\vec{w}^{[3]}_1, b^{[3]}_1)$ و$(\vec{w}^{[3]}_2, b^{[3]}_2)$ و$(\vec{w}^{[3]}_3, b^{[3]}_3)$، بتحسب

$$a^{[3]}_1 = g\left(\vec{w}^{[3]}_1 \cdot \vec{a}^{[2]} + b^{[3]}_1\right), \quad a^{[3]}_2 = g\left(\vec{w}^{[3]}_2 \cdot \vec{a}^{[2]} + b^{[3]}_2\right), \quad a^{[3]}_3 = g\left(\vec{w}^{[3]}_3 \cdot \vec{a}^{[2]} + b^{[3]}_3\right)$$

لاحظ النمط في $\vec{w}^{[3]}_1 \cdot \vec{a}^{[2]}$: الـ parameters شايلة superscript ‏$[3]$ لأنها تبع layer 3، بينما الـ activations شايلة $[2]$ لأنها مخرج layer 2، اللي بقى مدخل layer 3.

اختبار سريع من الفيديو: activation الـ neuron **التاني** في layer 3 هي

$$a^{[3]}_2 = g\left(\vec{w}^{[3]}_2 \cdot \vec{a}^{[2]} + b^{[3]}_2\right)$$

— نفس الـ subscript ‏2 والـ superscript ‏$[3]$ لـ parameters الـ neuron ده، والمدخل هو الـ vector كله $\vec{a}^{[2]}$، مش رقم واحد زي $a^{[2]}_2$.

## الصيغة العامة

لأي layer اسمها $l$ وأي unit رقم $j$:

$$a^{[l]}_j = g\left(\vec{w}^{[l]}_j \cdot \vec{a}^{[l-1]} + b^{[l]}_j\right)$$

- Superscript ‏$[l]$ = layer رقم $l$؛ subscript ‏$j$ = unit (neuron) رقم $j$ في الـ layer دي. "Unit" و"neuron" بيستخدموا بالتبادل.
- الـ dot product مع $\vec{a}^{[l-1]}$، activations الـ layer اللي قبلها.
- $g$ اسمها **activation function** لأنها بتطلع قيمة الـ activation. لحد دلوقتي $g$ دايماً sigmoid؛ الأسبوع الجاي activation functions تانية ممكن تتركب مكانها.

حته ترميز أخيرة: ادي الـ input vector ‏$\vec{x}$ اسم تاني، $\vec{a}^{[0]}$. كده نفس الصيغة تشتغل على layer 1 كمان: $\vec{a}^{[1]}$ بتتحسب من $\vec{a}^{[0]} = \vec{x}$.

بكده تقدر تحسب activations أي layer من activations الـ layer اللي قبلها والـ parameters. اللي جاي: تجميع ده في algorithm الـ inference.

## جرّب بنفسك

1. Network فيها input layer وhidden layers اتنين وoutput layer. بنقول فيها كام layer؟
2. اكتب صيغة activation الـ unit رقم 5 في layer 2، وقول كل index معناه إيه.

## لينكات

- اللي قبله: [[05 - Neural network layer - عربي]]
- اللي بعده: [[07 - Inference making predictions (forward propagation) - عربي]]
