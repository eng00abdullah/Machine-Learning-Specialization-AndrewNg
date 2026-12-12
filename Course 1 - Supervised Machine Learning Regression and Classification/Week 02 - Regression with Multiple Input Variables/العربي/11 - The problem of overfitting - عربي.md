# مشكلة الـ overfitting

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 11 من 14 (10 دقايق) — النسخة الإنجليزي: [[11 - The problem of overfitting]]

## Underfit وjust right وoverfit

أسعار البيوت بتهدا مع زيادة الحجم. تلات موديلات على نفس الداتا:

- **Linear** ($x$ بس): خط مستقيم، بيفوّت نمط الهدوء. مش راكب حتى على داتا التدريب كويس. ده **underfitting**، وبيتسمى كمان **high bias**. الـ algorithm عنده تصور مسبق قوي (bias) إن السعر function خطية في الحجم، رغم إن الداتا بتقول العكس. وخلي بالك: الـ "bias" التقني ده مختلف عن الـ bias ضد أعراق أو أجناس معينة، اللي بيهم برضه بس معنى تاني.
- **Quadratic** ($x$ و$x^2$): منحنى راكب كويس إلى حد ما، مش بالظبط. غالباً هيتنبأ ببيت جديد كويس. الأداء الكويس على أمثلة مش في داتا التدريب اسمه **generalization**، والموديل ده بيعمم كويس. سميه **just right**.
- **Polynomial من الدرجة الرابعة** ($x$ و$x^2$ و$x^3$ و$x^4$) على 5 أمثلة تدريب: المنحنى بيعدي على الخمس نقط بالظبط، والـ cost $J = 0$. بس متموّج جداً، طالع نازل، حتى بيتنبأ إن بيوت أكبر أرخص من بيوت أصغر. ده **overfitting**، وبيتسمى كمان **high variance**: راكب على داتا التدريب كويس زيادة عن اللزوم ومش هيعمم. High variance لأن لو داتا التدريب اختلفت حاجة بسيطة، الـ function المركبة ممكن تطلع مختلفة خالص، فالتنبؤات بتتغير كتير.

التلات حالات جنب بعض:

![](../Charts/chart-overfitting.png)

نسخة Goldilocks: بارد أوي (underfit)، سخن أوي (overfit)، وjust right في النص. الهدف موديل لا high bias ولا high variance. Features كتير أوي بتميل للـ overfit؛ وfeatures قليلة أوي بتميل للـ underfit.

## نفس القصة في الـ classification

حجم الورم $x_1$ والعمر $x_2$، دواير حميدة قدام علامات x خبيثة، وdecision boundary للـ logistic regression ($z = 0$):

- $z$ خطي عادي: boundary خط مستقيم، ماشي بس مش عظيم. Underfit، high bias.
- ضيف حدود quadratic: الـ boundary بيبقى شبه ellipse، بيصنف أغلب النقط صح، وكام علامة x وسط الدواير. Just right، بيعمم كويس.
- Polynomial درجة عالية جداً: الـ boundary بيلوي نفسه عشان يركب على كل نقطة تدريب بالظبط. Overfit، high variance، مش هيعمم على مرضى جداد.

التلات decision boundaries:

![](../Charts/chart-classification-overfit.png)

## جرّب بنفسك

1. موديل جاب $J = 0$ على داتا التدريب. هل ده كويس تلقائياً؟ ليه أو ليه لا؟
2. طابق المصطلحات: underfit وoverfit وhigh bias وhigh variance. أنهي أزواج معناها تقريباً نفس الحاجة؟

## لينكات

- اللي قبله: [[10 - Polynomial regression - عربي]]
- اللي بعده: [[12 - Addressing overfitting - عربي]]
