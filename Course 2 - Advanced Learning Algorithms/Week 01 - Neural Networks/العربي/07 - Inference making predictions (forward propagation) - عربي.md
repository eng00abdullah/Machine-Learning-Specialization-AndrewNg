# Inference making predictions (forward propagation)

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 7 من 17 (6 دقايق) — النسخة الإنجليزي: [[07 - Inference making predictions (forward propagation)]]

## المثال: رقم 0 ولا 1؟

التعرف على الأرقام المكتوبة بخط الإيد، مبسط لـ binary classification: الصورة دي 0 ولا 1؟ الصورة 8×8، يعني 64 قيمة شدة pixel (‏255 = أبيض ساطع، 0 = أسود، ودرجات رمادي في النص). الـ network فيها hidden layers اتنين — **25 unit**، بعدين **15 unit** — وoutput layer فيها unit واحدة بتدي احتمال إن الرقم 1.

## تسلسل الحسابات

1. **$\vec{x} \to \vec{a}^{[1]}$:** layer 1 بتحسب $\vec{a}^{[1]}$ من الـ 64 مدخل. فيها 25 رقم لأن الـ layer فيها 25 unit، بـ parameters ‏$\vec{w}^{[1]}_1 \dots \vec{w}^{[1]}_{25}$ و$b^{[1]}_1 \dots b^{[1]}_{25}$. (كتابة $\vec{a}^{[0]}$ بدل $\vec{x}$ نفس المعنى.)
2. **$\vec{a}^{[1]} \to \vec{a}^{[2]}$:** layer 2 بتحسب $\vec{a}^{[2]}$ من $\vec{a}^{[1]}$، بـ 15 unit وparameters ‏$\vec{w}^{[2]}_1 \dots \vec{w}^{[2]}_{15}$ و$b^{[2]}_1 \dots b^{[2]}_{15}$.
3. **$\vec{a}^{[2]} \to a^{[3]}$:** الـ output layer فيها unit واحدة، فـ $a^{[3]}$ رقم واحد. اختيارياً اعمل threshold لـ $a^{[3]}_1$ عند 0.5 لتصنيف ثنائي: الرقم 1، أيوه ولا لا.

كل خطوة هي نفس حساب الـ layer من الفيديوهين اللي فاتوا: $a^{[l]}_j = g(\vec{w}^{[l]}_j \cdot \vec{a}^{[l-1]} + b^{[l]}_j)$.

الرسم ده بيبين الـ architecture وتدفق الـ activations من الشمال لليمين.

![](../Charts/chart-forward-prop.png)

## Forward propagation

لأن الحساب ماشي من الشمال لليمين — تبدأ من $\vec{x}$، تحسب $\vec{a}^{[1]}$، بعدين $\vec{a}^{[2]}$، بعدين $a^{[3]}$ — وبتنشر الـ activations في الاتجاه الأمامي، الـ algorithm اسمه **forward propagation**. مخرج الـ network ممكن يتكتب $f(\vec{x})$ كمان، زي linear وlogistic regression في الكورس الأول.

الـ forward propagation عكس اتجاه **backpropagation** (backward propagation)، الـ algorithm المستخدم في التعلم/التدريب، وده الأسبوع الجاي.

ملحوظة architecture: units أكتر في الأول وأقل كل ما تقرب من المخرج (25 ← 15 ← 1 هنا) اختيار نموذجي جداً.

بالـ forward propagation تقدر تنزّل parameters حد تاني درّبها ونشرها على الإنترنت، وتشغّل inference على الـ data بتاعتك. اللي جاي: تنفيذ ده في TensorFlow.

## جرّب بنفسك

1. في network الأرقام، كام رقم في $\vec{a}^{[1]}$ و$\vec{a}^{[2]}$ و$a^{[3]}$، وليه؟
2. إيه اللي مخلي دي propagation "أمامية"، والنسخة العكسية بتستخدم في إيه؟

## لينكات

- اللي قبله: [[06 - More complex neural networks - عربي]]
- اللي بعده: [[08 - Inference in Code - عربي]]
