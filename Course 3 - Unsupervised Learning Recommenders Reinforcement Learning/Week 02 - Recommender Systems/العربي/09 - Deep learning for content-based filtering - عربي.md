# Deep learning for content-based filtering

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 9 من 15 (9 دقايق) — النسخة الإنجليزي: [[09 - Deep learning for content-based filtering]]

طريقة كويسة تبني بيها content-based filtering algorithm هي deep learning — ودي الطريقة اللي أنظمة تجارية مهمة وstate of the art كتير بتتبني بيها النهاردة. الإعداد من الفيديو اللي فات: من features المستخدم محتاجين نحسب $v_u$، ومن features الفيلم محتاجين نحسب $v_m$، بحيث الـ dot product بتاعهم يتوقع التقييم.

## شبكتين ("towers")

استخدم neural network للمستخدم وواحدة للفيلم:

- **User network** بتاخد features المستخدم $x_u$ (السن، الجنس، البلد، وهكذا) كـ input، تعديها على كام dense layer، وتطلع $v_u$. خد بالك إن الـ output layer فيه 32 unit، فـ $v_u$ عبارة عن قايمة 32 رقم — على عكس معظم الشبكات اللي شفناها، آخر layer مش unit واحدة.
- **Movie network** بتاخد features الفيلم $x_m$ (سنة الإصدار، النجوم، وهكذا) وتطلع $v_m$، برضه 32 رقم.

والتقييم المتوقع من المستخدم $j$ للفيلم $i$ بيبقى

$$\hat{y}^{(i,j)} = v_u^{(j)} \cdot v_m^{(i)}$$

الشبكتين مش لازم يبقى ليهم نفس الـ architecture: ممكن يبقى عندهم أعداد مختلفة من hidden layers وأعداد مختلفة من units في كل layer. بس الـ output layers لازم يتطابقوا في الحجم، لأن الـ dot product محتاج $v_u$ و$v_m$ يبقوا نفس البعد.

لحد دلوقتي كنا بنتوقع تقييم بالنجوم (1–5 أو 0–5). لو بدل كده الـ labels binary — $y$ بيقول المستخدم عجبه الـ item أو عمله favourite ولا لأ — طبّق sigmoid function على الـ dot product واقرا النتيجة كاحتمالية:

$$P\left(y^{(i,j)} = 1\right) = g\left(v_u^{(j)} \cdot v_m^{(i)}\right)$$

تقدر كمان ترسم الشبكتين مع بعض كأنهم شبكة واحدة كبيرة: user network فوق بتطلع $v_u$، وmovie network تحت بتطلع $v_m$، وdot product في الآخر بيدي التوقع.

الرسم اللي تحت بيوري إعداد الـ two towers ده، مع user tower بيطلع $v_u$ وitem tower بيطلع $v_m$ والـ dot product بتاع الاتنين بيدي التقييم المتوقع.

![](../Charts/chart-content-towers.png)

## التدريب: cost واحدة للشبكتين

الموديل ده عنده parameters كتير — كل الـ weights والـ biases المعتادة بتاعة الشبكتين. بيتدربوا بـ cost function شبه بتاعة collaborative filtering جداً. على كل أزواج مستخدم–فيلم عندك ليهم label فعلاً، يعني حيث $r(i, j) = 1$، اجمع مربع الخطأ بين التوقع والتقييم الحقيقي:

$$J = \sum_{(i,j):\, r(i,j) = 1} \left( v_u^{(j)} \cdot v_m^{(i)} - y^{(i,j)} \right)^2$$

(زائد حد الـ regularization المعتاد بتاع neural networks لو عايز تشجع الـ parameters تفضل صغيرة).

النقطة الأساسية: مفيش إجراء تدريب منفصل للـ user network والـ movie network. الـ cost الواحدة دي بتحكم على الشبكتين مع بعض حسب $v_u \cdot v_m$ بيتوقع $y^{(i,j)}$ كويس قد إيه، وgradient descent (أو optimizer تاني) بيظبط كل parameters الشبكتين مرة واحدة عشان يخلي $J$ أصغر ما يمكن. Parameters مختلفة بتدي vectors $v_u$ و$v_m$ مختلفة؛ والتدريب بيدوّر على الـ parameters اللي الـ vectors بتاعتها تخلي التوقعات دقيقة.

ده كمان مثال حلو على قوة عامة للـ neural networks اتذكرت قبل كده مع decision trees: سهل تاخد neural networks متعددة وتحطهم مع بعض يشتغلوا بتناغم كنظام أكبر. هنا user network وmovie network اتجمعوا، مع الـ inner product بتاع مخرجاتهم كتوقع، وده ادى architecture أعقد وقوية جداً.

## إيجاد items شبه بعض، والحساب المسبق

بعد التدريب، $v_m^{(i)}$ بيبقى vector من 32 رقم بيوصف الفيلم $i$، فتقدر تلاقي أفلام شبهه بنفس طريقة collaborative filtering features: دوّر على أفلام $k$ حيث المسافة المربعة $\| v_m^{(k)} - v_m^{(i)} \|^2$ صغيرة.

والأحسن إن ده ممكن يتحسب مسبقاً. شغّل compute server بالليل على الكتالوج كله ولكل فيلم احسب أكتر 10 أو 20 فيلم شبهه. وبعدين لما مستخدم يتصفح فيلم بكرة، الـ items الشبهه تبقى موجودة جاهزة للعرض. القدرة على الحساب المسبق ده هتطلع مهمة جداً لما نكبّر لكتالوج ضخم، وده الفيديو الجاي.

## ملحوظتين عمليتين

أولاً، feature engineering مهم: عملياً، المطورين غالباً بيقضوا وقت كبير في تصميم الـ features اللي بتتغذى لخوارزميات content-based دي بعناية، ولو بتبني واحد تجارياً المجهود ده يستاهل.

ثانياً، حدّ من الحدود: زي ما اتوصف، ده ممكن يبقى مكلف حسابياً جداً لو الكتالوج ضخم، لأنك بشكل ساذج هتشغل الشبكة على كل item عشان تلاقي أحسنهم. الفيديو الجاي بيوري إزاي تخليه يـ scale لكتالوجات ضخمة جداً.

## جرّب بنفسك

1. User network بتطلع 32 رقم وmovie network بتطلع 32 رقم. ينفع user network يبقى عندها 3 hidden layers بينما movie network عندها 2؟ إيه الحاجة الواحدة اللي لازم تتطابق بينهم، وليه؟
2. مع binary labels (عجبه / معجبوش)، التوقع بيتغير إزاي مقارنة بتوقع تقييم بالنجوم؟ اكتب المعادلة.

## لينكات

- اللي قبله: [[08 - Collaborative filtering vs Content-based filtering - عربي]]
- اللي بعده: [[10 - Recommending from a large catalogue - عربي]]
