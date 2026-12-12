# الـ Gradient descent

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 15 من 20 (8 دقايق) — النسخة الإنجليزي: [[15 - Gradient descent]]

## الـ algorithm اللي بيلاقي أقل نقطة

**Gradient descent** هو الطريقة المنهجية لإيجاد $w$ و$b$ اللي بيقللوا $J(w,b)$. وبيستخدم في كل الـ ML — مش linear regression بس، لكن تدريب neural networks متقدمة (deep learning، الكورس التاني) كمان. وبيتعمم: يقدر يقلل cost فيها parameters كتير، $J(w_1, w_2, \dots, w_n, b)$، مش اتنين بس.

## بيشتغل إزاي: امشِ لتحت

1. ابدأ بتخمينات أولية لـ $w$ و$b$. في linear regression القيم الأولية مش مهمة أوي؛ $w = 0$ و$b = 0$ اختيار شائع.
2. غيّر $w$ و$b$ شوية كل مرة، وكل مرة حاول تقلل $J$.
3. اقف لما $J$ تستقر عند أقل نقطة أو قريب منها.

تخيل سطح الـ cost كحديقة فيها تلال. انت واقف على تل وعاوز توصل لقاع وادي. لف 360 درجة وبص حواليك واسأل: خطوتي الصغيرة تروح أنهي اتجاه عشان أنزل بأسرع ما يمكن؟ ده اتجاه **steepest descent** (أشد انحدار). خد الخطوة، وكرر من النقطة الجديدة — بص، اخطي، بص، اخطي — لحد ما توصل لقاع وادي، **local minimum**.

## الـ local minima ونقط البداية

للـ functions اللي مش على شكل طبق (زي costs الـ neural networks)، ممكن يكون فيه أكتر من وادي. ابدأ خطوتين على اليمين والـ gradient descent ممكن يخلص في وادي تاني خالص. قيعان الواديين الاتنين local minima: لما تبدأ تنزل في واحد، الـ gradient descent مش هيوديك للتاني.

> [!tip]- تلميح
> في linear regression مع squared error cost، القلق ده بيختفي: الـ cost دايماً طبق فيه global minimum واحدة (فيديو 19). الـ local minima مهمة في الموديلات الأعقد.

## جرّب بنفسك

1. ليه نقطة البداية ممكن تغيّر الـ gradient descent هيخلص فين؟
2. إيه "اتجاه أشد انحدار" في صورة التل؟

## لينكات

- اللي قبله: [[14 - Visualization examples - عربي]]
- اللي بعده: [[16 - Implementing gradient descent - عربي]]
