# Using per-item features

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 2 من 15 (10 دقايق) — النسخة الإنجليزي: [[02 - Using per-item features]]

## نضيف features لكل فيلم

نبدأ بنفس البيانات: أربعة users قيّموا بعض الأفلام الخمسة. دلوقتي افترض إن عندنا كمان features بتوصف كل فيلم. هنا عندنا اتنين features: الـ $x_1$ بيقول الفيلم romance قد إيه، والـ $x_2$ بيقول الفيلم action قد إيه.

مثلاً Love at Last رومانسي جداً ومفيهوش action خالص، فالـ features بتاعته $x^{(1)} = [0.9, 0]$. وNonstop Car Chases فيه romance بسيط وaction كتير، فالـ features بتاعته $[0.1, 1.0]$. وCute Puppies of Love رومانسي على الآخر تقريباً: $x^{(3)} = [0.99, 0]$.

الـ notation لحد دلوقتي: $n_u = 4$ users، و$n_m = 5$ أفلام، ودلوقتي $n = 2$ features لكل فيلم.

الرسم اللي تحت بيحط الأفلام في مساحة الـ features الاتنين، الـ romance على محور والـ action على المحور التاني.

![](../Charts/chart-per-item-features.png)

## التنبؤ بتقييمات user واحد

خد Alice (user رقم 1). بنتنبأ بتقييمها للفيلم $i$ بنموذج خطي، زي الـ linear regression بالظبط:

$$\text{التقييم المتوقع} = w^{(1)} \cdot x^{(i)} + b^{(1)}$$

افترض إن $w^{(1)} = [5, 0]$ و$b^{(1)} = 0$. ساعتها لفيلم Cute Puppies of Love، اللي Alice لسه ما قيّمتوش:

$$w^{(1)} \cdot x^{(3)} + b^{(1)} = 5(0.99) + 0(0) + 0 = 4.95$$

وده منطقي: Alice ادت 5 نجوم للفيلمين الـ romance وصفر لأفلام الـ action، فتوقع حوالي 4.95 لفيلم romance تاني معقول جداً. الـ parameters بتاعتها معناها عملياً: "أنا بهتم بالـ romance بوزن 5 وبالـ action بوزن صفر".

كل user ليه الـ parameters بتاعته. عموماً التقييم المتوقع للـ user رقم $j$ على الفيلم $i$ هو

$$w^{(j)} \cdot x^{(i)} + b^{(j)}$$

يعني إحنا بنعمل نموذج linear regression منفصل لكل user من الـ $n_u$ users، وكلهم بيستخدموا نفس الـ features بتاعة الأفلام $x^{(i)}$.

## الـ cost function لـ user واحد

افتكر إن $r(i,j) = 1$ لو الـ user رقم $j$ قيّم الفيلم $i$، و$y^{(i,j)}$ هو التقييم ده. وnotation جديدة: $m^{(j)}$ هو عدد الأفلام اللي الـ user رقم $j$ قيّمها.

عشان نتعلم $w^{(j)}$ و$b^{(j)}$ لـ user واحد $j$، بنستخدم الـ squared error، وبنجمع بس على الأفلام اللي الـ user قيّمها فعلاً، ونضيف regularization term:

$$J(w^{(j)}, b^{(j)}) = \frac{1}{2m^{(j)}} \sum_{i:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2m^{(j)}} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

دي الـ cost المعتادة بتاعة الـ linear regression بعدد $m^{(j)}$ مثال تدريب: متوسط مربع الخطأ بين التوقع والتقييم الحقيقي، زائد $\lambda$ في مجموع مربعات الأوزان عشان نمنع الـ overfitting. خد بالك إن $n$ هي عدد الـ features في $x^{(i)}$ وهي نفسها عدد العناصر في $w^{(j)}$.

تبسيط صغير: $m^{(j)}$ مجرد ثابت بيضرب الـ cost كلها، فشيل القسمة عليه مش هيغير أنهي $w^{(j)}$ و$b^{(j)}$ بيقللوا الـ cost. وفي الـ recommender systems الأسهل نكتب الـ cost من غيره:

$$J(w^{(j)}, b^{(j)}) = \frac{1}{2} \sum_{i:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

## الـ cost function لكل الـ users

عشان نتعلم parameters كل الـ users — $w^{(1)}, b^{(1)}, w^{(2)}, b^{(2)}, \dots, w^{(n_u)}, b^{(n_u)}$ — بنجمع الـ cost بتاعة كل user على كل الـ users:

$$J(w^{(1)}, b^{(1)}, \dots, w^{(n_u)}, b^{(n_u)}) = \frac{1}{2} \sum_{j=1}^{n_u} \sum_{i:\, r(i,j)=1} \left( w^{(j)} \cdot x^{(i)} + b^{(j)} - y^{(i,j)} \right)^2 + \frac{\lambda}{2} \sum_{j=1}^{n_u} \sum_{k=1}^{n} \left( w_k^{(j)} \right)^2$$

قلل دي بـ gradient descent (أو أي optimizer تاني) وهتطلع parameters بتتنبأ بتقييمات كل الـ users. التوقع $w^{(j)} \cdot x^{(i)} + b^{(j)}$ بيلعب نفس دور $f(x)$ في الـ linear regression، بس هنا عندنا نموذج لكل user.

## المشكلة

كل ده افترض إن عندنا أصلاً features كويسة $x_1$ و$x_2$ لكل فيلم. دي هتيجي منين عملياً؟ لو عندك catalogue ضخم، إنك تصنف كل فيلم romance قد إيه وaction قد إيه بإيدك هيبقى متعب، واتنين features أصلاً مش هيوصفوا حاجة كتير. الفيديو الجاي هيعدل الـ algorithm عشان يتعلم الـ features من التقييمات نفسها.

## جرّب بنفسك

1. Carol بتحب الـ action ومبتحبش الـ romance. أنهي $w^{(3)}$ و$b^{(3)}$ يناسبوا تقييماتها تقريباً، وهيتوقعوا كام لفيلم Nonstop Car Chases اللي الـ features بتاعته $[0.1, 1.0]$؟
2. ليه الـ cost بتجمع بس على $i$ اللي $r(i,j) = 1$، مش على كل الأفلام الـ $n_m$؟

## لينكات

- اللي قبله: [[01 - Making recommendations - عربي]]
- اللي بعده: [[03 - Collaborative filtering algorithm - عربي]]
