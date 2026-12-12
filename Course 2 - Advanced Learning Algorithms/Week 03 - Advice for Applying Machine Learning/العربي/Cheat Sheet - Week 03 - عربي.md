# Cheat Sheet - Week 03: Advice for Applying Machine Learning

الكورس: Advanced Learning Algorithms (Andrew Ng, Coursera)

## العادة الأساسية: شخّص قبل ما تستثمر

لما الموديل يعمل أخطاء كبيرة مش مقبولة، الخطوات الممكنة تشمل داتا أكتر، features أقل، features أكتر، polynomial features، أو تغيير $\lambda$. حاجات هتنفع وحاجات هتضيع شهور. الـ **diagnostic** اختبار بيقولك أنهي اتجاه يستاهل التجربة قبل ما تستثمر الوقت.

## قيّم على داتا الموديل ما اتدربش عليها

Training error ممكن يبقى قريب من صفر لموديل overfit (polynomial من الدرجة الرابعة بيعدي على 5 نقط) بينما الـ generalization وحش. قسّم الداتا:

- Train/test: غالباً 70/30 أو 80/20.
- Train/CV/test: غالباً 60/20/20. درّب الـ parameters على train، اختار الموديل (الدرجة، $\lambda$، المعمارية) بأقل $J_{cv}$، وبعدين بلّغ $J_{test}$ مرة واحدة.

في regression، خطأ التقييم غالباً من غير حد الـ regularization:

$$J_{train}=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}(f(\vec{x}^{(i)})-y^{(i)})^2$$

$$J_{cv}=\frac{1}{2m_{cv}}\sum_{i=1}^{m_{cv}}(f(\vec{x}_{cv}^{(i)})-y_{cv}^{(i)})^2, \qquad J_{test}=\frac{1}{2m_{test}}\sum_{i=1}^{m_{test}}(f(\vec{x}_{test}^{(i)})-y_{test}^{(i)})^2$$

في classification استخدم نسبة اللي اتصنف غلط، أو متوسط logistic loss، على كل تقسيمة. لو اخترت بالـ test set، خطأ الـ test هيبقى متفائل؛ عشان كده الـ CV موجود.

## Bias و variance

| النمط | التشخيص | المعنى |
|---|---|---|
| $J_{train}$ عالي، و$J_{cv}$ قريب منه | High bias (underfitting) | الموديل بسيط زيادة / regularized زيادة |
| $J_{train}$ واطي، و$J_{cv}$ أعلى بكتير | High variance (overfitting) | الموديل بيحفظ داتا التدريب |
| الفجوتين كبار مقارنة بالـ baseline | High bias و high variance | ممكن، ويا رب مش كتير |

كل ما درجة الـ polynomial تزيد، $J_{train}$ بيقل على طول بينما $J_{cv}$ بيقل وبعدين يزيد. أقل نقطة في $J_{cv}$ هي الـ sweet spot.

## Regularization و lambda

Cost التدريب فيه العقوبة:

$$J(\vec{w},b)=\frac{1}{2m}\sum_{i=1}^{m}(f(\vec{x}^{(i)})-y^{(i)})^2+\frac{\lambda}{2m}\sum_j w_j^2$$

جرّب قيم زي $\lambda=0,0.01,0.02,0.04,\dots,10$ (مضاعفة تقريباً)، اختار أقل $J_{cv}$، وبعدين قيس $J_{test}$.

- $\lambda$ كبير زيادة: الـ parameters بتتقلص ناحية صفر، high bias، و$J_{train}$ و$J_{cv}$ عاليين.
- $\lambda$ صغير زيادة: عقوبة قليلة، high variance، $J_{train}$ واطي بس $J_{cv}$ عالي.

## Baseline level of performance

قارن training error باللي ممكن يتحقق، مش بالصفر. الـ baseline ممكن ييجي من أداء البشر، أو خوارزمية منافسة، أو خبرة بأنظمة مشابهة.

مثال الكلام: خطأ الـ baseline (البشر) 10.6%، training error 10.8%، CV error 14.8%. الـ avoidable bias بس $10.8-10.6=0.2$ نقطة؛ المشكلة الأكبر فجوة $14.8-10.8=4.0$ نقطة للـ CV، يعني variance. لو baseline 10.6% وtraining 15.0% وCV 19.7%، الفجوتين (4.4 و4.7) كبار: high bias وhigh variance.

## Learning curves

ارسم $J_{train}$ و$J_{cv}$ قصاد حجم الـ training set $m$. مع $m$ صغير، training error واطي وCV error عالي. كل ما $m$ يكبر، $J_{train}$ بيزيد و$J_{cv}$ بيقل.

- High bias: المنحنيين بيتقابلوا عند خطأ عالي. داتا أكتر مش هتصلح؛ استخدم موديل أكبر، features أكتر/أحسن، polynomial features، أو $\lambda$ أصغر.
- High variance: فجوة كبيرة لسه موجودة بس بتقفل. داتا أكتر غالباً هتساعد؛ جرّب كمان features أقل أو $\lambda$ أكبر.

## تجرب إيه بعد كده

| الإصلاح | بيساعد أساساً في |
|---|---|
| أمثلة تدريب أكتر | High variance |
| مجموعة features أصغر | High variance |
| Features إضافية | High bias |
| Polynomial features | High bias |
| تقليل $\lambda$ | High bias |
| زيادة $\lambda$ | High variance |

## Neural networks والـ bias/variance

شبكة كبيرة تقدر تظبط الـ training set كويس جداً (bias واطي). مع regularization مناسبة، شبكة أكبر غالباً بتعمل على الأقل زي الأصغر؛ التكلفة الأساسية حسابات. اللوب العملي: درّب؛ لو $J_{train}$ عالي، كبّر الشبكة؛ لو $J_{cv}\gg J_{train}$، هات داتا أكتر أو regularize أكتر؛ كرر. الـ regularization في الفيديو بيستخدم $\lambda$ حوالين 0.01 كنقطة بداية مثال، ولسه بيختار بالـ CV.

## التطوير التكراري وتحليل الأخطاء

التطوير لوب: اختار المعمارية/الداتا/الـ hyperparameters، درّب، شغّل diagnostics (bias/variance، error analysis)، قرر التغيير الجاي، كرر. البدء بسرعة بنظام بسيط والتكرار غالباً أحسن من تصميم كل حاجة مقدماً، خصوصاً لو المشكلة جديدة.

Error analysis: بص يدوياً على أمثلة CV اللي اتصنفت غلط وعدّ الفئات. مثال spam: 500 إيميل CV، 100 اتصنفوا غلط؛ وسط الأخطاء 21 pharmaceutical spam، 18 phishing، 7 unusual routing، 3 deliberate misspellings. إصلاح الـ misspellings ممكن يشيل بالكتير 3 من 100 خطأ، فالأولوية للفئات الأكبر. لو الأخطاء حوالين 1,000، خد عينة حوالين 100-200 تبص عليها.

## إضافة داتا والـ augmentation

داتا أكتر بتساعد أساساً لما المشكلة variance. اجمع داتا موجهة لفئات الأخطاء المهمة. **Data augmentation** بيعمل نسخ متحولة واقعية بنفس الـ label: إزاحات، تدوير، تغيير حجم، تغيير تباين، ضوضاء خلفية للصوت. التحويلات لازم تعكس تنوع حقيقي؛ ضوضاء عشوائية مش بتحصل في النشر مش هتساعد كتير. Data synthesis الفكرة القريبة: توليد أمثلة جديدة صناعياً.

## Transfer learning

أعد استخدام شبكة pre-trained على داتا كبيرة مرتبطة وبنفس نوع الـ input. مثال: 1,000,000 صورة، 1,000 class، وبعدين أرقام 0-9. انسخ الطبقات الأولى $W^{[1]},\dots,W^{[4]}$، واستبدل خرج الـ 1,000 وحدة بـ 10 وحدات.

- Option 1: جمّد الطبقات المنسوخة، درّب طبقة الخرج الجديدة بس. أحسن مع داتا قليلة جداً.
- Option 2: اعمل fine-tune لكل الـ parameters، مبدأة من الـ pre-training. أحسن مع داتا أكتر.

الخطوة 1 supervised pre-training؛ الخطوة 2 fine-tuning. تقدر تنزّل شبكة pre-trained بتاعة حد تاني (ImageNet، BERT، موديلات شبه GPT). أحياناً حوالين 50 صورة بس ممكن تشتغل بعد pre-training، بس مش علاج لكل حاجة.

## دورة المشروع الكاملة

حدد نطاق المشروع، اجمع داتا، درّب الموديل، انشره، وبعدين راقبه وصينه. النشر غالباً inference server ورا API بيستقبل $\vec{x}$ ويرجع $\hat{y}$. سجّل المدخلات والتنبؤات، راقب data shift (العالم بيتغير: مشاهير جداد، slang جديد، أنواع كاميرات جديدة)، ورجّع الفشل لجمع الداتا وإعادة التدريب. الجانب التشغيلي ده غالباً اسمه MLOps.

## العدالة والتحيز والأخلاقيات

الموديلات ممكن تميّز (أدوات توظيف، قرارات قروض، face recognition متدرب على mug shots)، وتقوي stereotypes، وتُساء استخدامها (deepfakes من غير إفصاح، محتوى سام بيكبر التفاعل، بوتات تعليقات مزيفة، نصب وspam). مفيش checklist قصيرة تضمن العدالة. ممارسات مفيدة: فريق متنوع، قراءة الأدبيات والمعايير، تدقيق الأداء حسب المجموعات الفرعية قبل النشر، خطة تخفيف وrollback، ومراقبة مستمرة بعد النشر. المخاطر مهمة: تصنيف حبوب قهوة غلط مش زي حرمان حد من قرض.

## Datasets منحرفة: precision وrecall وF1

لو بس 0.5% من المرضى عندهم مرض نادر، التنبؤ دايماً بـ $\hat{y}=0$ بيجيب 99.5% accuracy وملوش لازمة. Accuracy مضللة لما الـ classes منحرفة جداً.

مثال confusion matrix: TP=15، FP=5، FN=10، TN=70.

$$\text{Precision}=\frac{TP}{TP+FP}=\frac{15}{15+5}=0.75$$

$$\text{Recall}=\frac{TP}{TP+FN}=\frac{15}{15+10}=0.60$$

Precision: من المرضى اللي اتنبأ إنهم positive، كام واحد فعلاً كده. Recall: من المرضى اللي فعلاً positive، لقينا كام. التنبؤ دايماً بصفر بيدي recall صفر.

مفاضلة الـ threshold: اتنبأ بـ 1 لما $f(\vec{x})\ge$ threshold. رفع الـ threshold (0.5 لـ 0.7 أو 0.9) بيزود precision وبيقلل recall؛ تقليله (لـ 0.3) بيعمل العكس. اختار حسب تكلفة false positives قصاد false negatives، أو تلقائياً بـ F1:

$$F_1=\frac{1}{\frac12\left(\frac1P+\frac1R\right)}=\frac{2PR}{P+R}$$

F1 هو الـ harmonic mean؛ بيركز على الأقل من precision/recall. مثال الفيديو: $(P,R)=(0.5,0.4)\Rightarrow F_1=0.444$؛ $(0.7,0.1)\Rightarrow0.175$؛ $(0.02,1.0)\Rightarrow0.0392$. المتوسط العادي كان هيضلل ويفضل الأخير.
