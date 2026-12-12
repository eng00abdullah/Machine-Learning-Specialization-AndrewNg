# Collaborative filtering vs Content-based filtering

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 8 من 15 (9 دقايق) — النسخة الإنجليزي: [[08 - Collaborative filtering vs Content-based filtering]]

الفيديو ده بيبدأ النوع التاني من recommender systems، وهو content-based filtering، عن طريق مقارنته بـ collaborative filtering.

## الطريقتين

في **collaborative filtering**، بترشح items بناءً على تقييمات مستخدمين ادوا تقييمات شبه تقييماتك. مجموعة مستخدمين بيقيّموا مجموعة items، والخوارزمية بتفهم إزاي تستخدم ده عشان ترشحلك items جديدة.

في **content-based filtering**، بترشح بدل كده بناءً على features المستخدم وfeatures الـ item، وبتدوّر على match كويس بين الاتنين. لسه عندك نفس بيانات التقييمات — $r(i, j) = 1$ لو المستخدم $j$ قيّم الـ item رقم $i$، و$y^{(i,j)}$ هو التقييم ده — بس دلوقتي الخوارزمية تقدر كمان تستخدم اللي إنت عارفه عن المستخدم وعن الـ item، وده ممكن يدي matches أحسن من collaborative filtering الصافي.

الرسم اللي تحت بيحط الطريقتين جنب بعض: تقييمات من مستخدمين شبهك على ناحية، وfeatures مستخدم بتتقارن بـ features item على الناحية التانية.

![](../Charts/chart-collab-vs-content.png)

## أمثلة على الـ features

في recommender أفلام، features المستخدم ممكن تشمل:

- سن المستخدم.
- الجنس، كـ one-hot feature (مثلاً male / female / unknown، حسب ما المستخدم معرف نفسه)، شبه الـ one-hot features بتاعة decision trees.
- البلد، برضه one-hot — وبما إن فيه حوالي 200 بلد في العالم، دي one-hot feature بحوالي 200 قيمة ممكنة.
- سلوك فات: خد أشهر 1000 فيلم في الكتالوج واعمل 1000 feature بيقولوا المستخدم شاف أنهي فيهم.
- متوسط التقييم لكل genre: من كل أفلام الـ romance اللي المستخدم قيّمها، متوسط تقييمه كان كام؟ ونفس الكلام للـ action، وهكذا لكل genre. خد بالك إن الـ feature دي مبنية من تقييمات المستخدم نفسه — وده تمام خالص؛ مفيش أي مشكلة إن feature vector يعتمد على التقييمات.

الحاجات دي مع بعض بتعمل user feature vector بنكتبه $x_u^{(j)}$ للمستخدم $j$ (الـ subscript اللي هو $u$ معناه user).

Features الفيلم ممكن تشمل سنة الفيلم، نوعه أو أنواعه، features بتعبر عن اللي نقاد بيقولوه في reviews، وبرضه features مبنية على التقييمات زي متوسط تقييم الفيلم — أو حتى متوسط التقييم لكل بلد أو لكل demographic. دي بتعمل movie feature vector اسمه $x_m^{(i)}$ للفيلم $i$ (الـ subscript اللي هو $m$ معناه movie).

الـ feature vectors الاتنين مش لازم يبقوا نفس الحجم. Features المستخدم ممكن تبقى مثلاً 1500 رقم بينما features الفيلم 50 رقم بس. ده عادي.

## من الـ features للـ match: $v_u$ و $v_m$

قبل كده كنا بنتوقع تقييم المستخدم $j$ للفيلم $i$ على إنه $w^{(j)} \cdot x^{(i)} + b^{(j)}$. في content-based filtering، شيل حد $b^{(j)}$ (طلع إن ده مش بيضر الأداء) وغيّر الـ notation:

- $v_u^{(j)}$: vector بيتحسب من features المستخدم $j$، والمفروض يعبر عن تفضيلات المستخدم ده.
- $v_m^{(i)}$: vector بيتحسب من features الفيلم $i$.

والتقييم المتوقع بيبقى مجرد الـ dot product:

$$\hat{y}^{(i,j)} = v_u^{(j)} \cdot v_m^{(i)}$$

عشان تشوف اختيار كويس للـ vectors دي ممكن يبقى شكله إيه، تخيل إن $v_u$ بيبدأ بأرقام زي $4.9, 0.1, \dots$ حيث الرقم الأول بيعبر عن المستخدم بيحب romance قد إيه والتاني بيحب action قد إيه، بينما $v_m$ بيبدأ بـ $4.5, 0.2, \dots$ بيعبر عن الفيلم ده romance قد إيه وaction قد إيه. الـ dot product بيضرب القايمتين عنصر بعنصر ويجمع كل حاجة، وده بيدي إحساس المستخدم ده هيحب الفيلم ده قد إيه: واحد بيحب romance مع فيلم romance بيدي حاصل ضرب كبير في أول coordinate.

قيد مهم: بينما $x_u$ و$x_m$ ممكن أطوالهم تختلف جداً، $v_u$ و$v_m$ لازم يبقوا نفس البعد بالظبط، لأنك متقدرش تعمل dot product لـ vectors بأحجام مختلفة. ممكن الاتنين يبقوا مثلاً 32 رقم.

فالمشكلة كلها بتبقى: معطى features مستخدم $x_u^{(j)}$، إزاي نحسب vector التفضيلات المختصر $v_u^{(j)}$؟ ومعطى features فيلم $x_m^{(i)}$، إزاي نحسب $v_m^{(i)}$؟ ده اللي الفيديو الجاي بيجاوب عليه، باستخدام neural networks.

## جرّب بنفسك

1. User vector هو $v_u = (4.9, 0.1)$ وmovie vector هو $v_m = (4.5, 0.2)$. التقييم المتوقع $v_u \cdot v_m$ كام؟ وإيه اللي هيحصل للتوقع مع فيلم action عنده $v_m = (0.2, 4.5)$؟
2. ليه $x_u$ ممكن يبقى 1500 feature بينما $x_m$ يبقى 50 بس، لكن $v_u$ و$v_m$ لازم يبقوا نفس الطول، مثلاً 32؟

## لينكات

- اللي قبله: [[07 - Finding related items - عربي]]
- اللي بعده: [[09 - Deep learning for content-based filtering - عربي]]
