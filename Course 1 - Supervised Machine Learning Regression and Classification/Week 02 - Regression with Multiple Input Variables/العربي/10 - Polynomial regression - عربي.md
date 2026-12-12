# الـ Polynomial regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 10 من 14 (7 دقايق) — النسخة الإنجليزي: [[10 - Polynomial regression]]

## تركيب منحنيات بـ features مهندسة

الـ **polynomial regression** = multiple linear regression بس بعض الـ features قوى للـ feature الأصلية. لسه linear regression في الـ parameters؛ المنحنى جاي من الـ features.

داتا بيوت السعر فيها بيهدا مع زيادة الحجم. الاختيارات:

- Quadratic: features $x$ و$x^2$، موديل $f(x) = w_1 x + w_2 x^2 + b$. بيركب أحسن، بس الـ quadratic في الآخر **بينزل تاني**، والبيوت الأكبر المفروض متبقاش أرخص.
- Cubic: features $x$ و$x^2$ و$x^3$، موديل $f(x) = w_1 x + w_2 x^2 + w_3 x^3 + b$. المنحنى بيطلع تاني مع زيادة الحجم، وده منطقي أكتر.
- الجذر التربيعي: $f(x) = w_1 x + w_2 \sqrt{x} + b$. الجذر التربيعي بيهدا بالتدريج ومبينزلش أبداً. اختيار معقول برضه.

تركيب خط مستقيم وquadratic وcubic على داتا بيوت بتتهدا:

![](../Charts/chart-polynomial-fits.png)

## الـ feature scaling بيبقى حاسم

لو الحجم $x$ بيتراوح 1 لـ 1,000 قدم مربع، يبقى $x^2$ بيتراوح 1 لـ 1,000,000 و$x^3$ بيتراوح 1 لـ 1,000,000,000. الـ ranges دي مختلفة بشكل وحشي، فمع الـ gradient descent لازم تعمل feature scaling عشان تجيبهم لـ ranges متقاربة.

## تستخدم أنهي features؟

عندك اختيار حقيقي هنا. بعدين، في Course 2، هتشوف عملية منهجية لمقارنة موديلات بـ features مختلفة وقياس أنهي بيؤدي أحسن. دلوقتي، اعرف بس إن الاختيار موجود، وإن الـ features المهندسة ممكن تدّي موديل أحسن بكتير.

ملحوظة جانبية: **scikit-learn** هي مكتبة الـ ML مفتوحة المصدر المشهورة المستخدمة في شركات AI كبيرة كتير؛ الـ linear regression بتاعتها بتاخد كام سطر كود. ومع ذلك، اتعلم تنفذها بنفسك الأول عشان متبقاش black box.

## جرّب بنفسك

1. ليه الموديل الـ quadratic ممكن يكون اختيار وحش لأسعار البيوت حتى لو راكب على داتا التدريب كويس؟
2. لو $x$ بيتراوح 1 لـ 1,000، إيه ranges الـ $x^2$ والـ $x^3$، ولازم تعمل إيه قبل الـ gradient descent؟

## لينكات

- اللي قبله: [[09 - Feature engineering - عربي]]
- اللي بعده: [[11 - The problem of overfitting - عربي]]
