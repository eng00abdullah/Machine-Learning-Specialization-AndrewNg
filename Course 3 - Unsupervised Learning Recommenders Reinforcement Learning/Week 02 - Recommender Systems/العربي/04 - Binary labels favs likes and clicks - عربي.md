# Binary labels favs likes and clicks

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 4 من 15 (8 دقايق) — النسخة الإنجليزي: [[04 - Binary labels favs likes and clicks]]

## من النجوم لـ labels آه/لأ

أنظمة ترشيح حقيقية كتير معندهاش تقييمات نجوم أصلاً. بدل كده الـ label بيبقى binary: الـ user عجبه الـ item أو تفاعل معاه، أو لأ. الفيديو ده بيعمم الـ collaborative filtering للحالة دي، والتغيير شبه جداً الانتقال من linear regression لـ logistic regression في الكورس الأول.

في مثال الأفلام، label قيمته 1 ممكن يعني إن Alice شافت Love at Last وRomance Forever لحد الآخر، وصفر ممكن يعني إنها بدأت Nonstop Car Chases وشافت كام دقيقة وزهقت. أو 1 يعني إنها دست like أو favourite صراحة، وصفر يعني شافت الفيلم وما دستش. وعلامة الاستفهام لسه معناها إن الـ item لسه ما اتعرضش عليها، فما كانش عندها فرصة تتفاعل معاه أصلاً.

لو قدرنا نتنبأ كل user احتمال يعجبه الـ items اللي لسه ما شافهاش قد إيه، نقدر نقرر نرشحله أنهي.

## 1 وصفر و؟ ممكن يعنيوا إيه

في طرق كتير لتعريف الـ labels حسب التطبيق:

- **التسوق أونلاين:** 1 = الـ user اشترى الـ item بعد ما اتعرض عليه، صفر = اتعرض عليه وما اشتراش، ؟ = ما اتعرضش عليه أصلاً.
- **السوشيال ميديا:** 1 = عمل favourite أو like بعد ما شافه، صفر = شافه وما عملش like، ؟ = لسه ما شافوش.
- **الوقت اللي قضاه:** 1 = قضى على الأقل 30 ثانية على الـ item (يعني جذبه)، صفر = اتعرض عليه وقضى أقل من 30 ثانية، ؟ = ما اتعرضش عليه.
- **الإعلانات أونلاين:** 1 = داس على الإعلان، صفر = شاف الإعلان وما داسش، ؟ = ما شافش الإعلان أصلاً.

النمط ثابت: 1 يعني الـ user تفاعل بعد ما الـ item اتعرض عليه (داس، اشترى، عمل like، قضى وقت)، وصفر يعني اتعرض عليه وما تفاعلش، و؟ يعني لسه ما اتعرضش عليه. وكتير الـ labels دي بتستنتج من سلوك الـ user زي كده بدل ما تتطلب منه صراحة.

## النموذج: نضيف الـ logistic function

قبل كده التقييم المتوقع كان $w^{(j)} \cdot x^{(i)} + b^{(j)}$، مخرجات شبه الـ linear regression ممكن تبقى أي رقم. مع الـ binary labels بنتنبأ بدل كده باحتمال إن $y^{(i,j)} = 1$، بتمرير نفس الكمية على الـ logistic (sigmoid) function اللي هي $g$:

$$P\left(y^{(i,j)} = 1\right) = g\left(w^{(j)} \cdot x^{(i)} + b^{(j)}\right), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

فالنموذج بيتحول من حاجة شبه linear regression لحاجة شبه logistic regression، بنفس الـ parameters $w$ و$b$ والـ features $x$ اللي بتتعلم زي قبل كده.

## الـ cost function: binary cross-entropy

الـ squared error مش الـ cost المناسبة للـ binary labels، فبنبدلها بـ loss الـ logistic regression. لمثال واحد النموذج بيتوقع فيه $f$ (احتمال بين صفر وواحد) والـ label الحقيقي $y$، الـ loss هي

$$\text{loss}(f, y) = -y \log f - (1 - y) \log (1 - f)$$

دي الـ binary cross-entropy loss، نفس اللي بتستخدم في الـ logistic regression وفي الـ binary classification بالـ neural networks. هي بتعاقب التوقعات الغلط الواثقة جامد: لو $y = 1$ بس $f$ قريبة من صفر، $-\log f$ بتبقى ضخمة.

الـ cost الكاملة بتاعة الـ collaborative filtering بتجمع الـ loss دي على كل أزواج (item، user) اللي عندهم label، يعني اللي $r(i,j) = 1$:

$$J(w, b, x) = \sum_{(i,j):\, r(i,j)=1} \text{loss}\left(g\left(w^{(j)} \cdot x^{(i)} + b^{(j)}\right),\, y^{(i,j)}\right)$$

هنا $g(w^{(j)} \cdot x^{(i)} + b^{(j)})$ بيلعب دور $f$، اللي هو التوقع. وزي قبل كده بنقلل بالنسبة لـ parameters الـ users $w, b$ والـ features $x$ مع بعض، فالـ features لسه بتتعلم من البيانات بدل ما تتقدم جاهزة.

ده التعميم كله: نفس البنية، sigmoid على المخرجات، وcross-entropy بدل squared error. وده بيفتح الـ algorithm لمجال تطبيقات أوسع بكتير — مشتريات وlikes وclicks ووقت مشاهدة — أي حتة الإشارة فيها تفاعل أو لأ بدل نجوم.

الفيديوهات الجاية هتغطي تفاصيل تنفيذ بتخلي الـ algorithm يشتغل أحسن وأسرع، بدءاً بالـ mean normalization.

## جرّب بنفسك

1. لموقع تسوق، عرّف labels 1 وصفر و؟ لو الإشارة هي "ضفته للعربية". ليه مهم إن ؟ ما تتعاملش كأنها صفر؟
2. لو النموذج توقع $f = 0.9$ لـ item الـ user عجبه فعلاً ($y = 1$)، الـ loss كبيرة ولا صغيرة؟ ولو $y = 0$؟

## لينكات

- اللي قبله: [[03 - Collaborative filtering algorithm - عربي]]
- اللي بعده: [[05 - Mean normalization - عربي]]
