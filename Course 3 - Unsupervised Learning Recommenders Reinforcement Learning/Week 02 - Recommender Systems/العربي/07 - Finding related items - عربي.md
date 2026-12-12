# Finding related items

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 7 من 15 (7 دقايق) — النسخة الإنجليزي: [[07 - Finding related items]]

لما تبص على كتاب أو فيلم في موقع تسوق أو streaming، غالباً بيوريك حاجات تانية شبه اللي إنت بتبص عليه. Collaborative filtering بيديك طريقة طبيعية تعمل بيها كده، باستخدام الـ features اللي هو اتعلمها أصلاً.

## الحاجات الشبه بعض = feature vectors قريبة

Collaborative filtering بيتعلم feature vector اسمه $x^{(i)}$ لكل item رقم $i$. في أول الأسبوع استخدمنا مثال متخيل الـ features فيه معناها حاجات زي "الفيلم ده romance قد إيه" مقابل "action قد إيه". عملياً، لما الخوارزمية بتتعلم $x^{(i)}$ لوحدها، الـ features الفردية $x_1, x_2, x_3, \dots$ غالباً صعب تتفسر — متقدرش تقول بوضوح إن $x_1$ هي action و$x_2$ هي فيلم أجنبي. بس الـ vector كله على بعضه لسه بيقول حاجة حقيقية عن طبيعة الـ item.

فعشان تلاقي items شبه item رقم $i$، دوّر على item رقم $k$ الـ feature vector بتاعه $x^{(k)}$ قريب من $x^{(i)}$. القرب بيتمقاس بالمسافة المربعة:

$$\sum_{l=1}^{n} \left( x_l^{(k)} - x_l^{(i)} \right)^2 = \left\| x^{(k)} - x^{(i)} \right\|^2$$

حيث $n$ عدد الـ features. وبدل ما تاخد أقرب item واحد بس، خد الـ 5 أو 10 items اللي مسافاتهم أصغر حاجة، ودول الـ related items اللي تعرضهم للمستخدم. لأن الـ features بتعبر عن الـ item ده عبارة عن إيه، الـ items اللي features بتاعتها شبه بعض غالباً بتكون فعلاً شبه بعض.

الرسم اللي تحت بيوري feature vectors بتاعة items كنقط، وأقرب جيران لـ item معين متعلم عليهم بمسافاتهم الصغيرة منه.

![](../Charts/chart-related-items.png)

فكرة إيجاد related items دي هتطلع كمان building block مفيدة بعدين في الأسبوع لبناء recommender system أقوى.

## حدّين لـ collaborative filtering

**Cold start.** Collaborative filtering بيتعب لما الحاجة تبقى جديدة. لو فيلم لسه نازل ومحدش تقريباً قيّمه، هترتبه إزاي؟ ولو مستخدم جديد قيّم حاجات قليلة بس، هتوريه إيه يكون معقول؟ Mean normalization (الفيديو اللي فات) بتساعد كتير، بس المشكلة الأساسية لسه موجودة: لما التقييمات قليلة أوي لـ item أو لمستخدم، النتائج الخاصة بيه ممكن متبقاش دقيقة. دي مشكلة الـ cold start.

**صعب تستخدم side information.** Collaborative filtering معندوش طريقة طبيعية يستخدم بيها معلومات إضافية ممكن تكون عندك عن الـ items أو المستخدمين. عن فيلم ممكن تعرف نوعه، نجومه، الاستوديو، الميزانية، وحاجات أكتر. وعن مستخدم ممكن تعرف demographics زي السن والجنس والمكان، أو تفضيلات هو قالها بنفسه زي إنه بيحب أنواع أفلام معينة ومبيحبش غيرها. حتى الإشارات الصغيرة ممكن تساعد: IP address بتاع المستخدم بيقول كتير عن مكانه، وكونه على موبايل ولا desktop، أو بيستخدم أنهي web browser، ممكن يبقى مرتبط بتفضيلاته بشكل مفاجئ — مستخدمي Chrome وFirefox وSafari وMicrosoft Edge بيتصرفوا فعلاً بطرق مختلفة بشكل ملحوظ، فمع بيانات كفاية حتى الـ browser بيبقى تلميح للي الشخص ممكن يعجبه.

Collaborative filtering لسه عيلة خوارزميات قوية، بس الحدود دي هي اللي بتدفعنا للموضوع اللي جاي: content-based filtering، وهي طريقة state of the art مستخدمة في أنظمة تجارية كتير النهاردة، وتقدر تعالج كتير من الحدود دي.

## جرّب بنفسك

1. Item رقم $i$ الـ features بتاعته $x^{(i)} = (1, 0)$ وitem رقم $k$ عنده $x^{(k)} = (1.2, 0.1)$. قيمة $\|x^{(k)} - x^{(i)}\|^2$ كام؟ ولو item تاني على مسافة مربعة 0.5 من $i$، أنهي أقرب لـ $i$؟
2. مستخدم جديد سجل وقيّم فيلم واحد بس. ده يقع تحت أنهي حد من الحدين؟ وليه collaborative filtering بيتعب هنا؟

## لينكات

- اللي قبله: [[06 - TensorFlow implementation of collaborative filtering - عربي]]
- اللي بعده: [[08 - Collaborative filtering vs Content-based filtering - عربي]]
