# Demand Prediction

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 3 من 17 (8 دقايق) — النسخة الإنجليزي: [[03 - Demand Prediction]]

## Neuron واحد = وحدة logistic regression واحدة

المثال: بتبيع تيشرتات وعاوز تتنبأ التيشرت هيبقى **top seller** ولا لا. تجار التجزئة بيستخدموا ده في تخطيط المخزون والتسويق. ابدأ بـ feature واحدة، السعر $x$. الـ logistic regression هيركّب sigmoid ويطلع

$$a = \frac{1}{1 + e^{-(wx + b)}}$$

المخرج دلوقتي اسمه $a$، اختصار **activation** — مصطلح من علم الأعصاب معناه الـ neuron بيبعت مخرج عالي قد إيه للـ neurons اللي بعده. وحدة الـ logistic regression دي نموذج مبسط جداً لـ neuron واحد: كمبيوتر صغير شغلته الوحيدة ياخد رقم (أو كام رقم) ويطلع رقم — هنا احتمال إن التيشرت يبقى top seller.

الرسم ده بيبين الـ neuron الواحد: السعر يدخل، والاحتمال يطلع.

![](../Charts/chart-neuron.png)

بناء neural network بعد كده هو مجرد تجميع neurons من دول وتوصيلهم ببعض.

## أربع features وتلاتة hidden neurons

دلوقتي استخدم أربع features: **السعر**، **تكلفة الشحن**، **التسويق**، و**جودة الخامة**. كون التيشرت يبقى top seller غالباً بيعتمد على تلات عوامل وسيطة، فاعمل neuron لكل عامل:

- **Affordability** (القدرة على الشراء) — أساساً دالة في السعر + الشحن.
- **Awareness** (الوعي بالمنتج) — أساساً دالة في التسويق.
- **Perceived quality** (الجودة المتصورة) — أساساً دالة في السعر وجودة الخامة (التيشرت الغالي غالباً بيتصور إنه جودة عالية).

مخرجات التلاتة neurons دول بيدخلوا على neuron أخير بيطلع احتمال الـ top seller.

## Layers وactivations وhidden layer

- الـ **layer** تجميع neurons بياخدوا نفس المدخلات أو مدخلات شبه بعض ويطلعوا كام رقم مع بعض. الـ layer ممكن يكون فيها neurons كتير أو واحد بس.
- التلاتة اللي في النص بيعملوا layer؛ والـ neuron الأخير لوحده هو الـ **output layer**. وقائمة الـ features المدخلة هي الـ **input layer** — مجرد قائمة أرقام.
- الأرقام اللي الـ layer بتطلعها (affordability وawareness وperceived quality والاحتمال الأخير) اسمها **activations**.
- الـ layer اللي في النص اسمها **hidden layer**: في الـ training set انت شايف $x$ و$y$، بس محدش بيقولك القيم الصح للـ affordability والـ awareness والـ perceived quality. القيم دي مخفية.

في العملي، كل neuron في layer بيوصل **لكل** قيمة من الـ layer اللي قبلها — مش بتختار بإيدك كل neuron يشوف أنهي مدخلات. لو الـ affordability محتاجة السعر والشحن بس، الـ network تقدر تتعلم parameters تتجاهل التسويق والخامة. لو كتبنا الأربع features كـ vector اسمه $\vec{x}$، الـ network ببساطة: input vector ← hidden layer تطلع vector من 3 activations ← output layer تطلع رقم واحد.

الرسم ده بيبين الـ network كاملة وكل مدخل متوصل بكل hidden neuron.

![](../Charts/chart-demand-network.png)

## الفكرة الأساسية: features متعلمة

غطي النص الشمال من الرسم. اللي فاضل logistic regression عادية — بس بدل الـ features الأصلية (السعر والشحن والتسويق) بتستخدم affordability وawareness وperceived quality، اللي المفروض تكون أقدر على التنبؤ.

فطريقة للتفكير في الـ neural network: **logistic regression بتتعلم الـ features بتاعتها بنفسها.** في الكورس الأول كنت بتعمل feature engineering بإيدك (مثلاً العرض × العمق = مساحة الأرض). الـ neural network بتتعلم features بنفسها بدل ما تهندسها يدوياً — ومش محتاج حتى تقرر من الأول الـ hidden units تحسب إيه. لما تتدرب على data، بتكتشف ده لوحدها. ده اللي مخلي الـ neural networks قوية كده.

## Layers أكتر = قرارات architecture

تقدر تكدس hidden layers أكتر: مثلاً input ← hidden layer فيها 3 units ← hidden layer فيها 2 ← output، أو تلات hidden layers ورا بعض. اختيار عدد الـ hidden layers وعدد الـ units في كل layer هو اختيار **architecture** الـ network، وبيأثر على الأداء؛ بعدين في الكورس هتاخد نصايح لاختياره. (في بعض المراجع الـ network متعددة الـ layers دي بتتسمى **multilayer perceptron**.)

## جرّب بنفسك

1. ليه الـ layer اللي في النص اسمها "hidden"؟
2. بأنهي معنى الـ neural network هي "logistic regression بتتعلم الـ features بتاعتها"؟

## لينكات

- اللي قبله: [[02 - Neurons and the brain - عربي]]
- اللي بعده: [[04 - Example Recognizing Images - عربي]]
