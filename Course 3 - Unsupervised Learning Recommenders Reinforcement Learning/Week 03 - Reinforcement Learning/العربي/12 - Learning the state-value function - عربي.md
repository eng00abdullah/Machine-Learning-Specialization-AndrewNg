# Learning the state-value function

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 3: Reinforcement Learning
الفيديو 12 من 18 (17 دقايق) — النسخة الإنجليزي: [[12 - Learning the state-value function]]

## Neural network لـ Q(s,a)

الفكرة الأساسية للتحكم في الـ lunar lander، ولمسائل reinforcement learning تانية كتير، هي تدريب neural network تحسب، أو تقرّب، الـ state-action value function اللي هي $Q(s,a)$. أول ما يبقى عندك تقديرات كويسة لـ $Q(s,a)$، اختيار الـ actions بيبقى سهل، زي قبل كده.

عملياً، الشبكة بتاخد الـ state الحالية وaction مرشح كـ input وبتطلع تقدير لـ $Q(s,a)$ للزوج ده. للـ lunar lander، الـ state هي قائمة التمانية أرقام من الفيديو اللي فات: $x, y, \dot{x}, \dot{y}, \theta, \dot{\theta}, l, r$. والـ action واحد من أربعة — nothing وleft وmain وright — وبيترمز كـ one-hot vector من أربعة أرقام. أول action ممكن يكون $[1,0,0,0]$، والتاني $[0,1,0,0]$، وهكذا. جمع الـ state والـ action مع بعض بيدي قائمة من $8 + 4 = 12$ رقم، وبنسميها الـ input $x$ للشبكة.

دخّل الـ 12 رقم دول في شبكة فيها، قول، 64 وحدة في أول hidden layer، و64 وحدة في تاني hidden layer، ووحدة output واحدة. الـ output ده هو تقدير الشبكة لـ $Q(s,a)$. وبما إننا هندربها بطرق الـ neural networks، الـ output ده بيتشار ليه كمان كـ target value $y$ اللي عايزين الشبكة تقرّبه.

في الكود، باستخدام TensorFlow/Keras زي الفيديو، البنية دي شكلها كده (معروضة هنا زي الفيديو؛ TensorFlow مش متثبت في الـ workspace دي، فالمقتطف ده مش بيشتغل هنا):

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# input: 8 state numbers + 4 one-hot action numbers = 12
model = Sequential([
    Dense(64, activation="relu", input_shape=(12,)),
    Dense(64, activation="relu"),
    Dense(1),                     # output: estimate of Q(s, a)
])
model.compile(optimizer="adam", loss="mse")
```

خد بالك الشبكة مش بتعمل إيه. هي مش بتاخد state وتطلع action. هي بتاخد زوج state وaction وبتطلع قيمة. الـ reinforcement learning مختلف عن الـ supervised learning، بس جوه الخوارزمية لسه هنستخدم neural network بالطريقة دي، وده بيشتغل كويس.

لو الشبكة المدربة بتقدّر $Q(s,a)$ بدقة، فكل ما الـ lander يكون في state $s$ تقدر تقيّم الأربعة actions: $Q(s,\text{nothing})$ و$Q(s,\text{left})$ و$Q(s,\text{main})$ و$Q(s,\text{right})$. أكبر واحد فيهم بيقولك تاخد أنهي action. لو $Q(s,\text{main})$ هو الأكبر، شغّل المحرك الرئيسي.

## Bellman بيدينا أمثلة تدريب

فإزاي ندرب شبكة زي دي؟ الخطة هي استخدام الـ Bellman equation عشان نصنع مجموعة تدريب من الأمثلة $(x, y)$، وبعدين نطبق supervised learning عادي، زي مادة الـ neural networks من الكورس التاني بالظبط، عشان نتعلم العلاقة من $x$ لـ $y$.

افتكر الـ Bellman equation:

$$Q(s,a) = R(s) + \gamma \max_{a'} Q(s', a')$$

الطرف اليمين هو اللي $Q(s,a)$ المفروض تساويه، فسمي القيمة دي $y$. والـ input $x$ هو زوج الـ state والـ action $(s,a)$. شغل الشبكة إنها تتنبأ بـ $y$ من $x$. بلغة الـ supervised learning، إحنا بندرب دالة $f$ بـ parameters $w, b$ — أوزان وانحيازات الطبقات — بحيث الـ output بتاعها على input $x$ يكون قريب من الـ target $y$.

أمثلة التدريب بتيجي منين؟ من تجربة حاجات في المحاكي. حتى من غير policy كويسة، تقدر تاخد actions في الـ lunar lander، أحياناً عشوائية: شغّل الـ thruster الشمال، أو اليمين، أو المحرك الرئيسي، أو ما تعملش حاجة. كل محاولة بتقولك إنك كنت في state $s$، وخدت action $a$، وخدت reward $R(s)$، وانتهيت في state جديدة $s'$. الأربعة حتت دول بيكونوا tuple $(s, a, R(s), s')$. الـ action ممكن يكون كان كويس أو فظيع؛ في الحالتين، الـ tuple خبرة مفيدة.

اعمل كده مرات كتير — قول 10,000 مرة — وهتجمع tuples $(s_1, a_1, R(s_1), s'_1)$ و$(s_2, a_2, R(s_2), s'_2)$ وهكذا لحد الـ 10,000. كل tuple كفاية عشان يعمل مثال تدريب واحد. أول عنصرين بيدوا الـ input: $x_1$ هي $s_1$ و$a_1$ مع بعض، تمانية أرقام state زائد الـ one-hot action المكون من أربعة أرقام. وآخر عنصرين بيدوا الـ target، باستخدام الطرف اليمين من Bellman:

$$y_1 = R(s_1) + \gamma \max_{a'} Q(s'_1, a')$$

$y_1$ دي مجرد رقم، حاجة زي 12.5 أو 17 أو 0.5، والزوج $(x_1, y_1)$ بيبقى أول مثال تدريب. الـ tuple التاني بالمثل بيدي $x_2$ من $(s_2, a_2)$ و$y_2 = R(s_2) + \gamma \max_{a'} Q(s'_2, a')$، وهكذا، لحد ما يبقى عندك 10,000 مثال بـ inputs من 12 feature وtargets رقمية. التدريب بعدين بيقلل loss زي mean squared error بين تنبؤ الشبكة و$y$:

$$\text{loss} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x_i) - y_i \right)^2$$

فيه قلق واضح: حساب $y$ محتاج $Q(s',a')$، بس $Q$ هي الحاجة اللي لسه مش عارفينها أصلاً. الإجابة إن $Q$ هنا مجرد تخميننا الحالي، بيبدأ عشوائي تماماً، والخوارزمية بتحسن التخمين ده مع الوقت. القسم الجاي بيجمع الحلقة كلها مع بعض.

الرسم اللي تحت بيوري حلقة التدريب الكاملة: اتصرف، خزّن tuples، ابني targets بـ Bellman، درّب، وكرر بـ $Q$ أحسن.

![](../Charts/chart-dqn-loop.png)

## الخوارزمية الكاملة: DQN

الأول، ابدأ كل parameters الـ neural network عشوائياً. في البداية معندناش فكرة $Q$ إيه، فالشبكة العشوائية هي ببساطة تخميننا العشوائي الأولي لدالة $Q$، شبه الـ random initialisation قبل الـ gradient descent في الـ linear regression. اللي يهم هو ما إذا كانت الطريقة تقدر تحسنها بثبات.

بعدين كرر اللي جاي. خد actions في الـ lunar lander — في الأول عشوائية إلى حد كبير، أحياناً كويسة وأحياناً وحشة، مش مهم — وخزّن الـ tuples الناتجة $(s, a, R(s), s')$. ممكن تاخد مئات الآلاف من الخطوات في المجمل، فعشان ما تستخدمش ذاكرة زيادة، الممارسة الشائعة هي الاحتفاظ بأحدث 10,000 tuple بس. مخزن الخبرة الحديثة ده بيتسمى الـ replay buffer.

من وقت للتاني، درّب الشبكة. خد الـ 10,000 tuple المخزنين وابني مجموعة تدريب: لكل tuple، $x$ هي الـ 12 رقم من $(s,a)$، والـ target هو

$$y = R(s) + \gamma \max_{a'} Q(s', a')$$

حيث $Q$ على اليمين هي شبكتنا الحالية — في الأول اللي بدأت عشوائياً، فمش تخمين كويس، بس تخمين. درّب شبكة جديدة، سميها $Q_{\text{new}}$، عشان تقرّب $y$ من $x$، باستخدام supervised learning مع mean squared error. $Q_{\text{new}}$ دي المفروض تكون تقدير أحسن شوية للـ state-action value function الحقيقية، فحط $Q := Q_{\text{new}}$ وكمل.

الاستبدال ده هو محرك الطريقة كلها. في جولة التدريب الجاية، الـ targets بتتحسب بـ $Q$ أحسن، فـ $Q(s',a')$ تقدير أحسن، وده بيخلي الـ targets الجديدة أحسن، وده بيخلي الشبكة الجاية أحسن كمان. كرر ده مرات كتير — اتصرف، خزّن خبرة، ابني Bellman targets، درّب، حدّث $Q$ — والتقدير بيبقى تدريجياً تقريب كويس لـ $Q(s,a)$ الحقيقية، كويس كفاية عشان تختار بيه actions كويسة. أفكار كتير من دول من Mnih وآخرين.

الخوارزمية دي بتتسمى DQN، اختصار Deep Q Network، لأنها بتستخدم deep learning، يعني neural network، عشان تتعلم دالة $Q$. زي ما اتوصفت هنا هتشتغل نوعاً ما على الـ lunar lander: ممكن تاخد وقت طويل عشان تتقارب وممكن ما تنزلش بشكل مثالي. مع تحسينين، هيتغطوا في الفيديوهات الجاية، ممكن تشتغل أحسن بكتير.

## جرّب بنفسك

1. الـ tuple هو $(s, a, R(s), s')$. أنهي أجزاء بتكون الـ input $x$، وأنهي أجزاء بتكون الـ target $y$، وإيه صيغة $y$؟
2. في البداية خالص، تخمين الشبكة لـ $Q$ عشوائي، فالـ targets $y$ ضعيفة. ليه الخوارزمية لسه بتتحسن على جولات متكررة؟

## لينكات

- اللي قبله: [[11 - Lunar lander - عربي]]
- اللي بعده: [[13 - Algorithm refinement Improved neural network architecture - عربي]]
