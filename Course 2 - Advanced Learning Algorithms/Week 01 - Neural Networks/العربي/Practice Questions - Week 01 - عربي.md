# Practice Questions - Week 01 - عربي

جاوب كل سؤال الأول، بعدين افتح الإجابة المطوية عشان تتأكد من نفسك.

## 1. إيه الفرق بين الـ inference والـ training، والأسبوع ده عن أنهي واحد؟

> [!note]- الإجابة
> الـ inference استخدام neural network متدربة جاهزة للتنبؤ — مثلاً تنزيل parameters حد تاني درّبها وتشغيل forward propagation على الـ data بتاعتك. الـ training تعلم الـ parameters بنفسك من training set فيها labels ‏X, Y. الأسبوع 1 inference؛ والتدريب في الأسبوع 2.

## 2. أفكار الـ neural networks قديمة من عقود. ليه انتشرت بس في آخر عقد تقريباً؟

> [!note]- الإجابة
> قوتين: الـ data والـ compute. الـ data الرقمية انفجرت (إنترنت وموبايلات وسجلات رقمية)، والـ algorithms التقليدية زي logistic/linear regression بتوصل لثبات — data أكتر بالعافية بتساعدها — بينما الـ neural networks الكبيرة بتفضل تتحسن مع data أكتر. وفي نفس الوقت، hardware أسرع، خصوصاً GPUs، خلى تدريب networks كبيرة عملي.

## 3. في مثال demand prediction، إيه الأربع features المدخلة، والتلاتة hidden units بيمثلوا إيه، وليه الـ layer دي اسمها "hidden"؟

> [!note]- الإجابة
> Features: السعر وتكلفة الشحن والتسويق وجودة الخامة. Hidden units: affordability (أساساً سعر + شحن)، awareness (أساساً تسويق)، perceived quality (أساساً سعر + خامة). اسمها hidden لأن الـ training set بتديك x وy بس عمرها ما بتديك القيم الصح للـ affordability والـ awareness والـ perceived quality — دول مخفيين.

## 4. Ng بيقول neural network شبه logistic regression بتتعلم الـ features بتاعتها. اشرح بمثال الطلب.

> [!note]- الإجابة
> غطي النص الشمال من الـ network: وحدة المخرج logistic regression عادية، بس مدخلاتها affordability وawareness وperceived quality بدل الـ features الخام. الـ features الوسيطة دي متعلمة من الـ data بدل ما تتهندس يدوياً (عكس feature العرض x العمق اليدوية في الكورس الأول)، ومش محتاج حتى تقرر من الأول الـ hidden units تحسب إيه.

## 5. صورة وش 1000x1000 بتبقى feature vector كام رقم، وكل hidden layer بتتعلم إيه عادة؟

> [!note]- الإجابة
> 1000 x 1000 = ‏1,000,000 قيمة شدة pixel ‏(0-255). Layer 1 بتتعلم حواف قصيرة باتجاهات مختلفة في نوافذ صغيرة؛ layer 2 بتجمع الحواف في أجزاء وش (عين، ركن مناخير، ودن) في نوافذ أكبر؛ layer 3 بتجمع الأجزاء في أشكال وش كاملة. محدش برمج الكاشفات دي — الـ network بتتعلمها من الـ data. لو اتدربت على عربيات بدل كده، بتتعلم أجزاء وأشكال عربيات.

## 6. في network الطلب، a^[1] = [0.3, 0.7, 0.2] وa^[2] = 0.84. كل رقم معناه إيه، والتنبؤ الثنائي إيه؟

> [!note]- الإجابة
> a^[1] هي activation vector layer 1: ‏0.3 affordability و0.7 awareness و0.2 perceived quality. وa^[2] = 0.84 هي activation الـ output layer الوحيدة: احتمال 84% إنه top seller. الـ threshold عند 0.5 بيدي y-hat = 1.

## 7. اكتب الصيغة العامة لـ activation الـ unit رقم j في layer رقم l، واشرح كل index. وa^[0] إيه؟

> [!note]- الإجابة
> a^[l]_j = g(w^[l]_j . a^[l-1] + b^[l]_j). Superscript ‏[l] هي الـ layer، وsubscript ‏j هو الـ unit جوه الـ layer دي، والـ dot product مع activation vector الـ layer اللي قبلها a^[l-1]. وa^[0] مجرد اسم تاني للـ input vector ‏x، فالصيغة نفسها تشتغل على layer 1. وg هي الـ activation function (sigmoid الأسبوع ده).

## 8. Network فيها input layer وhidden layers فيها 25 و15 unit وoutput layer فيها unit واحدة (مثال الأرقام). دي كام layer، والأشكال خلال الـ forward propagation إيه؟

> [!note]- الإجابة
> دي network من 3 layers (الـ hidden + output بيتحسبوا، المدخل لا). ‏x فيها 64 رقم (صورة 8x8)، وa^[1] فيها 25، وa^[2] فيها 15، وa^[3] رقم واحد. الـ forward propagation بيحسبهم من الشمال لليمين؛ اعمل threshold لـ a^[3] عند 0.5 لتصنيف الرقم الثنائي.

## 9. في كود TensorFlow، ‏Dense(units=3, activation="sigmoid") بيخلق إيه، وlayer_1(x) بيعمل إيه؟ وليه x مكتوبة بأقواس مربعة مضاعفة؟

> [!note]- الإجابة
> Dense بيخلق dense layer (متصلة بالكامل) فيها 3 units بتستخدم sigmoid activation function. كائن الـ layer عبارة عن function: ‏layer_1(x) بيطبقه على المدخل ويرجع الـ 3 activations. الأقواس المضاعفة بتخلي x عبارة عن matrix ‏1x2 (صف واحد = مثال واحد، عمودين = اتنين features)، لأن TensorFlow بيمثل الـ data كـ matrices ‏2D للكفاءة على datasets كبيرة.

## 10. أشكال `np.array([[200, 17]])` و`np.array([[200], [17]])` و`np.array([200, 17])` إيه؟ والـ tensor إيه، وترجعه NumPy إزاي؟

> [!note]- الإجابة
> Row vector ‏1x2، وcolumn vector ‏2x1، و1D array من غير صفوف/أعمدة (أسلوب الكورس الأول). الـ tensor حاوية matrices الـ TensorFlow (‏a1 بتطبع shape ‏(1, 3) وdtype float32). ارجع بـ a1.numpy().

## 11. أعد كتابة الكود الصريح ده بأسلوب Sequential، وسمي calls التدريب والـ inference: layer_1 = Dense(3, sigmoid); a1 = layer_1(x); layer_2 = Dense(1, sigmoid); a2 = layer_2(a1).

> [!note]- الإجابة
> model = Sequential([Dense(units=3, activation="sigmoid"), Dense(units=1, activation="sigmoid")]) — الـ layers بتروح جوه Sequential على طول من غير متغيرات layer_1/layer_2. التدريب: model.compile(...) بعدين model.fit(X, y). الـ inference: ‏model.predict(X_new)، اللي بيشغّل forward propagation مكانك.

## 12. في function ‏dense(a_in, W, b) من الصفر، ليه units = W.shape[1]، وW[:, j] بتديك إيه؟

> [!note]- الإجابة
> W بتكدس weight vector كل unit كعمود، فعدد الأعمدة (shape[1]) يساوي عدد الـ units في الـ layer. وW[:, j] بتطلع العمود رقم j — parameter vector الـ unit رقم j — اللي بيتعمل له dot مع a_in، زائد b[j]، بعدين يعدي على الـ sigmoid.

## 13. مثال القهوة: x = [200, 17]، وparameters layer 1: ‏w1_1=[1,-2] وb=-1؛ w1_2=[-3,4] وb=1؛ w1_3=[5,-6] وb=2. احسب z^[1] وa^[1]. وليه a^[1] بتطلع [1, 0, 1] بالظبط؟

> [!note]- الإجابة
> z1 = 200(1) + 17(-2) - 1 = 165؛ وz2 = 200(-3) + 17(4) + 1 = -531؛ وz3 = 200(5) + 17(-6) + 2 = 900. فـ z^[1] = [165, -531, 900] وa^[1] هي sigmoid بتاعتها. sigmoid(165) وsigmoid(900) قريبين من 1 جداً، وsigmoid(-531) قريبة من 0 جداً، لدرجة إنهم بيتقربوا لـ [1, 0, 1] بالظبط.

## 14. ضرب matrices: احسب [1,2] . [3,4]؛ بعدين A^T W حيث صفوف A^T هي [1,2] و[-1,-2] وأعمدة W هي [3,4] و[5,6]. قول قاعدة الشكل وافحص (3x2) @ (2x4).

> [!note]- الإجابة
> Dot product: ‏1x3 + 2x4 = 11. ‏A^T W: صف 1 يدي [11, 17] ‏(1x3+2x4=11 و1x5+2x6=17)؛ صف 2 يدي [-11, -17]. فـ A^T W = [[11, 17], [-11, -17]]. قاعدة الشكل: (m x n) @ (n x p) = (m x p) — الأبعاد الداخلية لازم تتطابق لأن الـ dot products محتاجة vectors بنفس الطول؛ المخرج بياخد الأبعاد الخارجية. ‏(3x2) @ (2x4) صالحة وتدي 3x4.
