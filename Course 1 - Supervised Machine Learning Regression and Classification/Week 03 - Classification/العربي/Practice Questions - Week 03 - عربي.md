# Practice Questions - Week 03

جاوب على كل سؤال الأول، وبعدين افتح الإجابة المطوية عشان تتأكد من نفسك.

## 1. نظام بيعلّم العمليات الأونلاين fraudulent ولا لا. دي مشكلة نوعها إيه، والكلاسات إيه، وأنهي فيهم الـ positive class؟

> [!note]- الإجابة
> Binary classification: الـ y بتاخد قيمتين بس. Fraudulent عادة y = 1، الـ positive class (وجود fraud)؛ ومش fraudulent هي y = 0، الـ negative class. Positive وnegative معناها وجود وغياب، مش حلو ووحش، والتوزيع ممكن يتعكس.

## 2. ركّبت linear regression على حجم الورم قدام malignant (0/1) بـ threshold 0.5 واشتغلت. وبعدين مريض بورم malignant ضخم انضم للـ training set والتنبؤات ساءت. ليه؟

> [!note]- الإجابة
> النقطة البعيدة بتميل الخط الأحسن ناحيتها، فمكان ما الخط بيقطع 0.5 بيتحرك يمين. الـ decision boundary بتتحرك يمين رغم إن المثال ده المفروض ميغيرش تصنيف الأورام الأصغر، فأورام malignant بقت بتتنبأ benign. وlinear regression كمان بيتنبأ بقيم تحت 0 وفوق 1، وده ملوش معنى للفئات.

## 3. Logistic regression فيها كلمة "regression" في الاسم. هي regression algorithm؟ وبتطلع إيه؟

> [!note]- الإجابة
> لا — الاسم تاريخي. هي classification algorithm للـ binary classification. بتطلع رقم بين 0 و1، بيتفسر P(y = 1 | x)؛ والـ label y نفسه دايماً 0 أو 1 بس.

## 4. اكتب sigmoid function واحسب g(0). إيه اللي بيحصل كل ما z تكبر موجبة جداً، وسالبة جداً؟

> [!note]- الإجابة
> g(z) = 1 / (1 + e^-z). وg(0) = 1 / (1 + 1) = 0.5. z موجبة كبيرة: e^-z صغيرة جداً، فـ g(z) بتقرب من 1. z سالبة كبيرة: e^-z ضخمة، فـ g(z) بتقرب من 0. الـ output دايماً بين 0 و1.

## 5. موديل logistic طلع f(x) = 0.7 لورم. ده معناه إيه، واحتمالية الموديل الضمنية إن الورم benign كام؟

> [!note]- الإجابة
> الموديل بيقدر 70% احتمال إن y = 1 (malignant) given حجم الورم. وبما إن y هي 0 أو 1، الاحتماليات بتجمع 1، فاحتمال benign (y = 0) هو 30%.

## 6. اكتب موديل logistic regression اللي هو f_{w,b}(x) كامل، وسمي الخطوتين.

> [!note]- الإجابة
> خطوة 1: z = w.x + b (الجزء الخطي). خطوة 2: f_{w,b}(x) = g(z) = 1 / (1 + e^-(w.x + b))، تعدية z على الـ sigmoid.

## 7. بـ threshold 0.5، إمتى بالظبط logistic regression بيتنبأ y-hat = 1؟ اثبتها من شكل الـ sigmoid.

> [!note]- الإجابة
> اتنبأ 1 لما f(x) >= 0.5. وf(x) = g(z) >= 0.5 بالظبط لما z >= 0 (لأن g(0) = 0.5 وg بتزيد). فاتنبأ 1 بالظبط لما w.x + b >= 0، و0 لما w.x + b < 0.

## 8. Parameters w1 = 1 وw2 = 1 وb = -3. الـ decision boundary إيه، والتنبؤ عند (x1, x2) = (1, 1) وعند (2, 2) إيه؟

> [!note]- الإجابة
> الـ boundary مكان z = x1 + x2 - 3 = 0، الخط x1 + x2 = 3. عند (1, 1): z = -1 < 0، اتنبأ 0 (f(x) تحت 0.5). عند (2, 2): z = 1 >= 0، اتنبأ 1 (f(x) فوق 0.5).

## 9. إزاي تجيب decision boundary دائرية من logistic regression، وإمتى الـ boundary دايماً خط مستقيم؟

> [!note]- الإجابة
> استخدم polynomial features: z = w1 x1^2 + w2 x2^2 + b بـ w1 = w2 = 1 وb = -1 بتدي boundary x1^2 + x2^2 = 1، دايرة — اتنبأ 1 بره و0 جوه. حدود أعلى بتدي ellipses وأشكال غير منتظمة. بالـ features الأصلية بس x1, x2, ... الـ boundary اللي هي z = 0 دايماً خط مستقيم.

## 10. ليه squared error cost function وحشة لـ logistic regression، رغم إنها اشتغلت مع linear regression؟

> [!note]- الإجابة
> بـ f خطية، squared error cost بتبقى convex — طبق فيه global minimum واحد. بالـ sigmoid جوه f، squared error بتبقى non-convex ومتموجة بـ local minima كتير، فـ gradient descent ممكن يعلق. Logistic loss بترجع الـ cost convex تاني.

## 11. الـ label الحقيقي y = 1. احسب logistic loss لما f(x) = 0.5 ولما f(x) = 0.1. إيه اللي بيحصل كل ما f(x) تقرب من 0؟

> [!note]- الإجابة
> Loss = -log(f(x)). f = 0.5 بتدي -log(0.5) ≈ 0.69. f = 0.1 بتدي -log(0.1) ≈ 2.30. كل ما f(x) تقرب من 0 الـ loss بتقرب من ما لا نهاية — الموديل بيُعاقب بقوة على التنبؤ الواثق بالكلاس الغلط. حالة y = 0 صورة مراية بـ -log(1 - f(x)).

## 12. اكتب الـ loss المبسطة والـ cost الكاملة J(w, b)، واشرح ليه loss السطر الواحد بتساوي نسخة الحالتين.

> [!note]- الإجابة
> L(f(x), y) = -y log(f(x)) - (1 - y) log(1 - f(x)). لو y = 1 حد (1 - y) بيبقى 0 وبيختفي، ويفضل -log(f(x))؛ ولو y = 0 حد y بيختفي، ويفضل -log(1 - f(x)). الـ cost: J(w, b) = -(1/m) مجموع على i لـ [y^(i) log(f(x^(i))) + (1 - y^(i)) log(1 - f(x^(i)))]. جاية من maximum likelihood estimation وهي convex.

## 13. اكتب derivatives gradient descent لـ logistic regression. شكلها مطابق لـ linear regression — إيه المختلف فعلياً؟ وقول نصيحتين عمليتين من الفيديو.

> [!note]- الإجابة
> dJ/dw_j = (1/m) مجموع (f(x^(i)) - y^(i)) x_j^(i) وdJ/db = (1/m) مجموع (f(x^(i)) - y^(i)). الفرق مستخبي في f: linear regression f(x) = w.x + b، وlogistic f(x) = g(w.x + b) بالـ sigmoid. نصايح: تحديثات متزامنة؛ راقب J قدام iterations للـ convergence؛ vectorize للسرعة؛ feature scaling على ranges شبه بعض بيسرّع convergence؛ وscikit-learn تقدر تدربها بدالك.

## 14. اكتب regularized logistic cost وderivative الـ w_j بتاعتها. إيه اللي مش بيحصلها regularization، وزيادة lambda بتعمل إيه في الـ boundary والـ weights؟

> [!note]- الإجابة
> J(w, b) = logistic cost + (lambda / 2m) مجموع_{j=1}^{n} w_j^2. الـ derivative: dJ/dw_j = (1/m) مجموع (f(x^(i)) - y^(i)) x_j^(i) + (lambda / m) w_j. الـ b مش بيحصلها regularization، فتحديثها زي ما هو. Lambda أكبر بتعاقب weights الكبار أكتر، فبتصغر |w| وبتخلي decision boundary أنعم وأقل overfit؛ وlambda = 0 هي logistic regression العادية.
