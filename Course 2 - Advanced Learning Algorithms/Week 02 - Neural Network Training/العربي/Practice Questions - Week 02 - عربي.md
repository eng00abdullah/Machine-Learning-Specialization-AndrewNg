# Practice Questions - Week 02

جاوب كل سؤال الأول، وبعدين افتح الإجابة المطوية عشان تتأكد.

## 1. إيه التلات خطوات لتدريب neural network في TensorFlow، وكل واحدة بتحدد إيه؟

> [!note]- الإجابة
> 1) حدد الـ model بـ Sequential/Dense — المعمارية، يعني إزاي الخرج بيتحسب من الـ input والـ parameters (forward prop). 2) Compile بـ loss function (مثلاً BinaryCrossentropy)؛ متوسط الـ loss على الـ training set بيعرّف الـ cost J(W,B). 3) Fit بـ model.fit(X, y, epochs=...) لتصغير الـ cost على كل الـ parameters؛ epochs عدد خطوات خوارزمية التعلم.

## 2. اكتب binary crossentropy loss لمثال واحد. 'binary' و'crossentropy' معناهم إيه، وأنهي loss تستخدمه في regression بدل كده؟

> [!note]- الإجابة
> loss = -y log f(x) - (1-y) log(1-f(x))، نفس logistic regression. Crossentropy الاسم الإحصائي للدالة؛ binary لأن y صفر أو واحد. في regression استخدم squared error، (1/2)(f(x)-y)^2، يعني MeanSquaredError في TensorFlow.

## 3. ليه sigmoid activation وحش لوحدة مخفية بتمثل 'awareness' في مثال الـ demand؟ وإيه بديله؟

> [!note]- الإجابة
> Sigmoid بيحبس الـ activation في [0,1]، بس awareness مش binary — ممكن يبقى صغير أو كبير أو viral، يعني أي رقم غير سالب. ReLU، g(z)=max(0,z)، بيسمح بأي activation غير سالب.

## 4. اختار activations طبقة خرج: (a) spam/مش spam، (b) تغير سعر سهم بكرة، (c) سعر بيت. برر كل واحدة.

> [!note]- الإجابة
> (a) Sigmoid — binary classification، الخرج P(y=1). (b) Linear — y ممكن موجب أو سالب. (c) ReLU — y غير سالب، وReLU بيطلع قيم غير سالبة بس.

## 5. ليه ReLU هو الافتراضي للـ hidden layers بدل sigmoid؟ ادي السببين من الفيديو.

> [!note]- الإجابة
> 1) أرخص حسابياً: max(0,z) ضد أسّ ومقلوب. 2) الأهم، ReLU مسطح شمال بس، بينما sigmoid مسطح الناحيتين؛ المناطق المسطحة بتدي gradients صغيرة وبتبطّأ gradient descent.

## 6. وري إن network بـ linear activations في كل حتة هو linear regression بس. ولو الخرج بس sigmoid؟

> [!note]- الإجابة
> a1 = w1x+b1؛ a2 = w2a1+b2 = (w2w1)x + (w2b1+b2) = wx+b مع w=w2w1 وb=w2b1+b2 — دالة خطية، فالطبقات الزيادة مش بتضيف حاجة. Hidden خطي مع خرج sigmoid بينهار لـ logistic regression، 1/(1+e^-(w.x+b)).

## 7. Softmax طلع a1=0.30 وa2=0.20 وa3=0.15 لمسألة 4 classes. a4 كام، وليه؟ اكتب صيغة softmax العامة.

> [!note]- الإجابة
> a4 = 0.35، لأن الاحتمالات لازم مجموعها 1. عموماً z_j = w_j.x + b_j وa_j = e^{z_j} / sum_{k=1}^{N} e^{z_k} = P(y=j|x).

## 8. إيه softmax loss لما الـ label الصح y=j؟ وليه بيزق التدريب في الاتجاه الصح؟

> [!note]- الإجابة
> loss = -log a_j، بيستخدم احتمال الـ class الصح بس. -log a_j قريب من صفر لما a_j قريب من 1 وبيكبر بسرعة كل ما a_j يصغر، فتصغيره بيجبر الـ model يدي احتمال عالي للـ class الصح.

## 9. طبقة خرج softmax بتختلف إزاي عن وحدات خرج sigmoid/ReLU؟ TensorFlow بيسمي الـ loss إيه، وصفتينه معناهم إيه؟

> [!note]- الإجابة
> كل softmax activation بيعتمد على كل قيم z مرة واحدة (ده اللي بيخلي مجموعهم 1)، بينما sigmoid/ReLU/linear بيشتغلوا عنصر عنصر. الـ loss اسمه SparseCategoricalCrossentropy: categorical لأن y فئة، sparse لأن كل مثال ليه فئة واحدة بالظبط.

## 10. from_logits=True بيعمل إيه، وليه موصى بيه، والـ model بيطلع إيه لما تستخدمه؟

> [!note]- الإجابة
> طبقة الخرج بتبقى linear وبتطلع logits z؛ softmax/sigmoid بيندمج في الـ loss فـ TensorFlow يقدر يعيد ترتيب التعبير ويتجنب e^z الضخم أو e^{-z} الصغير، فيقلل تقريب floating-point. الـ model بيطلع logits، مش احتمالات — طبّق softmax/sigmoid بنفسك وقت التنبؤ.

## 11. Multiclass ضد multi-label: عرّف الاتنين بمثال، وقول طبقة خرج كل واحدة.

> [!note]- الإجابة
> Multiclass: y واحدة من N فئة (رقم 0-9) — طبقة خرج softmax، الاحتمالات مجموعها 1. Multi-label: كذا label ممكن ينطبق مرة واحدة (عربية، أتوبيس، ماشي في صورة واحدة)، y vector — sigmoid على كل output unit، الخرج مش لازم مجموعه 1 (أو networks منفصلة).

## 12. Adam بيختلف إزاي عن gradient descent؟ الفيديو بيستخدم learning rate ابتدائي كام، وتعمل بيه إيه؟

> [!note]- الإجابة
> Adam بيحتفظ بـ learning rate منفصل لكل parameter: كبّره لما الـ parameter يتحرك في نفس الاتجاه على طول، صغّره لما يتذبذب. لسه محتاج معدل عالمي ابتدائي (1e-3 في الفيديو)؛ جرّب كام قيمة أكبر/أصغر. أمتن ضد الاختيار وعادة أسرع بكتير — القياسي فعلياً.

## 13. في مثال EKG convolutional، اوصف الـ layers وأحجام النوافذ. إيه فايدتين الـ convolutional layers؟

> [!note]- الإجابة
> 100 input؛ أول conv layer 9 units كل واحد بيشوف نافذة 20 (x1-x20، x11-x30، ...، x81-x100)؛ تاني conv layer 3 units كل واحد بيشوف 5 activations؛ sigmoid output. الفوايد: حساب أسرع وغالباً data تدريب أقل / overfitting أقل.

## 14. لـ J(w)=w^2، هات المشتقة عند w=3 و2 و-3 بفكرة epsilon، وقول الصيغة العامة. وبعدين اشرح ليه backprop على computation graph بيكلف حوالي n+p خطوة، مش n x p.

> [!note]- الإجابة
> زق w بـ epsilon: عند w=3، J يزيد حوالي 6 epsilon، المشتقة 6؛ w=2 يدي 4؛ w=-3 يدي -6 (J بينقص). عموماً dJ/dw = 2w. Backprop بيروح يمين لشمال بيعيد استخدام مشتقات وسيطة (مثلاً dJ/da بيتحسب مرة، بيتستخدم لـ dJ/dw وdJ/db)، فكل مشتقات p parameter بتكلف حوالي n+p خطوة بدل إعادة forward prop لكل parameter (n x p).
