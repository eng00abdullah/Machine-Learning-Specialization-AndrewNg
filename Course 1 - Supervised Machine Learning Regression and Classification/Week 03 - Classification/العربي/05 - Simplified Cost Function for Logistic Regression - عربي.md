# الـ Simplified Cost Function for Logistic Regression

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 3: Classification
الفيديو 5 من 8 (8 دقايق) — النسخة الإنجليزي: [[05 - Simplified Cost Function for Logistic Regression]]

## سطر واحد بدل حالتين

الـ loss بتاعة الفيديو اللي فات كانت بحالتين حسب $y$. بما إن $y$ دايماً 0 أو 1 بس، الحالتين بيتلخصوا في تعبير واحد:

$$L(f(\vec{x}), y) = -y \log(f(\vec{x})) - (1 - y) \log(1 - f(\vec{x}))$$

اتأكد من التكافؤ:

- $y = 1$: الحد التاني فيه $(1 - y) = 0$ وبيختفي، ويفضل $-\log(f(\vec{x}))$. نفس اللي قبل كده.
- $y = 0$: الحد الأول فيه $y = 0$ وبيختفي، ويفضل $-\log(1 - f(\vec{x}))$. نفس اللي قبل كده.

معادلة واحدة، من غير تقسيم حالات — أسهل في التنفيذ.

## الـ cost function اللي الكل بيستخدمها

الـ cost هي متوسط الـ loss على الـ $m$ training examples. عوّض بالـ loss المبسطة وطلّع إشارة السالب بره:

$$J(\vec{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(f(\vec{x}^{(i)})\right) + \left(1 - y^{(i)}\right) \log\left(1 - f(\vec{x}^{(i)})\right) \right]$$

دي الـ cost function اللي تقريباً كل الناس بتستخدمها لتدريب logistic regression. الـ decision boundaries الأحسن بتدي قيم $J$ أقل؛ والأسوأ بتدي أعلى.

## الـ cost دي جت منين؟

باختصار، من الإحصاء: مشتقة من **maximum likelihood estimation**، طريقة مبدئية لإيجاد parameters الموديل. مش محتاج التفاصيل في الكورس ده — اعرف بس إن فيه مبرر أعمق، والمكسب العملي شفته خلاص: الـ cost دي convex، فـ gradient descent بيشتغل بثقة.

دلوقتي جاهزين نطبق gradient descent عليها.

## جرّب بنفسك

1. بالـ loss المبسطة، احسب الـ loss لـ $y = 1$ و$f(\vec{x}) = 0.8$، ولـ $y = 0$ و$f(\vec{x}) = 0.8$. أنهي أكبر، وده منطقي؟
2. في الـ loss المبسطة، إيه اللي بيقتل الحد غير المرغوب في كل حالة؟

## لينكات

- اللي قبله: [[04 - Cost function for logistic regression - عربي]]
- اللي بعده: [[06 - Gradient Descent Implementation - عربي]]
