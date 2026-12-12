# Cheat Sheet - Week 01: Neural Networks - عربي

الكورس: Advanced Learning Algorithms (Andrew Ng, Coursera)

## الصورة الكبيرة

- Neural network = layers من units بسيطة (neurons)، كل واحد حساب شبه logistic regression. بتتسمى كمان deep learning.
- **Inference** = استخدام network متدربة جاهزة للتنبؤ (الأسبوع ده). **Training** = تعلم الـ parameters من data فيها labels (الأسبوع الجاي).
- التاريخ: بداية الخمسينات، تعرف على الأرقام في التمانينات والتسعينات، تراجع أواخر التسعينات، رجوع من حوالي 2005 باسم "deep learning". الكلام الأول، ImageNet ‏2012 للرؤية، بعدين NLP.
- ليه دلوقتي: (1) datasets رقمية ضخمة — الـ ML التقليدي بيثبت مع data أكتر، والـ networks الكبيرة بتفضل تتحسن؛ (2) hardware سريع، خصوصاً GPUs.
- متاخدش تشبيه المخ حرفياً: الـ artificial neurons أبسط بكتير من البيولوجية، وإحنا بالعافية فاهمين المخ.

## Neuron والـ activation

- Neuron واحد = وحدة logistic regression واحدة: أرقام تدخل، رقم واحد يطلع.
- Activation ‏$a$ = مخرج الـ unit (بيـ"يولع" بقوة قد إيه للي بعده).

$$a = g(\vec{w} \cdot \vec{x} + b), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

- $g$ هي الـ **activation function** (sigmoid لحد دلوقتي؛ غيرها الأسبوع الجاي).

## Layers

- **Layer** = تجميع neurons بياخدوا نفس المدخلات ويطلعوا أرقام مع بعض.
- **Input layer** ‏(layer 0) = feature vector ‏$\vec{x} = \vec{a}^{[0]}$. **Hidden layers** = layers النص؛ قيمها الصح مش في الـ training set، عشان كده "hidden". **Output layer** = آخر layer.
- عدّ الـ layers: hidden + output، المدخل مش بيتحسب. 3 hidden + ‏1 output = "network من 4 layers".
- كل unit بيشوف **كل** قيمة من الـ layer اللي قبلها (dense layer). بيتعلم يتجاهل المدخلات اللي مش مهمة عن طريق الـ parameters.
- الحدس: neural network هي logistic regression **بتتعلم الـ features بتاعتها** بدل feature engineering يدوي. مثال الطلب: سعر/شحن/تسويق/جودة ← affordability وawareness وperceived quality ← P(top seller). قيم الفيديو: $\vec{a}^{[1]} = [0.3, 0.7, 0.2]$ و$a^{[2]} = 0.84$.
- Architecture = عدد الـ hidden layers + units كل layer؛ بيأثر على الأداء. Network متعددة الـ layers = multilayer perceptron.
- تسلسل التعرف على الوشوش (متعلم، مش مبرمج): layer 1 حواف قصيرة ← layer 2 أجزاء وش (عين، ركن مناخير، ودن) ← layer 3 أشكال وش كاملة. نفس الـ algorithm على عربيات بيتعلم أجزاء وأشكال عربيات. صورة 1000x1000 = ‏1,000,000 feature pixel ‏(0-255).

## الترميز وصيغة الـ layer

- Superscript ‏$[l]$ = layer رقم $l$. Subscript ‏$j$ = unit رقم $j$. و$\vec{a}^{[0]} = \vec{x}$.

$$a^{[l]}_j = g\left(\vec{w}^{[l]}_j \cdot \vec{a}^{[l-1]} + b^{[l]}_j\right)$$

- مثال: $a^{[3]}_2 = g(\vec{w}^{[3]}_2 \cdot \vec{a}^{[2]} + b^{[3]}_2)$ — parameters من layer 3، وinput vector من layer 2.
- تنبؤ ثنائي: threshold للـ activation الأخيرة عند 0.5 ← $\hat{y} \in \{0, 1\}$.

## Forward propagation (inference)

- احسب $\vec{a}^{[1]}$، بعدين $\vec{a}^{[2]}$، ... من الشمال لليمين لحد المخرج. المخرج بيتكتب $f(\vec{x})$ كمان.
- مثال الأرقام: صورة 8x8 = ‏64 مدخل ← 25 unit ← 15 unit ← unit واحدة. الأشكال: $\vec{x}$ ‏(64) ← $\vec{a}^{[1]}$ ‏(25) ← $\vec{a}^{[2]}$ ‏(15) ← $a^{[3]}$ رقم واحد.
- Architecture نموذجية: units أكتر في الأول، أقل قرب المخرج.
- الاتجاه العكسي: backpropagation، للتدريب (الأسبوع الجاي).

## كود TensorFlow

```python
x = np.array([[200.0, 17.0]])                    # 1x2 matrix, double brackets
layer_1 = Dense(units=3, activation="sigmoid")   # dense = fully connected
a1 = layer_1(x)                                  # layer is a function; a1 is 1x3
layer_2 = Dense(units=1, activation="sigmoid")
a2 = layer_2(a1)                                 # 1x1
yhat = 1 if a2 >= 0.5 else 0
```

- مثال القهوة: حرارة + مدة ← قهوة حلوة/وحشة؛ الحلوة بس في مثلث صغير (بارد/قصير = مش مستوية، سخن/طويل = محروقة). نقطة المثال: 200 درجة، 17 دقيقة. Activations توضيحية: a1 = [0.2, 0.7, 0.3] وa2 = 0.8.
- أسلوب Sequential (الاتفاقية: layers جوه على طول، من غير متغيرات layer_1/layer_2):

```python
model = Sequential([Dense(units=3, activation="sigmoid"),
                    Dense(units=1, activation="sigmoid")])
model.compile(...)        # next week
model.fit(X, y)           # train
model.predict(X_new)      # inference / forward prop
```

- Model الأرقام: Dense(25) ← Dense(15) ← Dense(1)، كلهم sigmoid.

## أشكال الـ data: NumPy مقابل TensorFlow

- بعد الـ matrix = rows x columns. ‏`[[1,2,3],[4,5,6]]` عبارة عن 2x3.
- `np.array([[200, 17]])` = row vector ‏1x2. و`np.array([[200],[17]])` = column vector ‏2x1. و`np.array([200, 17])` = ‏1D array (أسلوب الكورس الأول، مفيش صفوف/أعمدة).
- اتفاقية TensorFlow: data كـ matrices ‏2D (كفاءة على datasets كبيرة). مثال واحد = صف واحد.
- Tensor = حاوية matrices الـ TensorFlow. ‏`a1` بتطبع shape ‏(1, 3) وdtype float32. حوّل بـ `a1.numpy()`. مخرج unit واحدة `a2` عبارة عن matrix ‏1x1.

## Forward prop من الصفر (NumPy)

- تسمية الكود: $a^{[1]}_1$ ← `a1_1`، و$\vec{w}^{[2]}_1$ ← `w2_1` (layer_unit).
- Parameters layer 1 القهوة: w1_1=[1,-2] وb=-1؛ w1_2=[-3,4] وb=1؛ w1_3=[5,-6] وb=2. بـ x=[200,17]: ‏z = [165, -531, 900] وa^[1] = [1, 0, 1].
- Dense layer عامة: كدّس weight vectors الـ units كـ **أعمدة** في matrix ‏$W$؛ والـ biases في vector ‏$\vec{b}$.

```python
def dense(a_in, W, b):
    units = W.shape[1]        # columns of W = number of units
    a_out = np.zeros(units)
    for j in range(units):
        w = W[:, j]           # j-th column
        z = np.dot(w, a_in) + b[j]
        a_out[j] = sigmoid(z)
    return a_out

a1 = dense(x, W1, b1); a2 = dense(a1, W2, b2)   # string layers together
```

- $W$ الكبيرة = matrix؛ الصغيرة = vectors/scalars.

## التنفيذ الـ vectorized (فيديوهات اختيارية)

- Vectorization = استبدال الـ loops بضرب matrices؛ الـ GPUs/CPUs ممتازة في matmul. ده سبب توسع الـ deep learning.
- كل حاجة بتبقى 2D: ‏$Z = A_{in} W + B$، بعدين $A_{out} = g(Z)$ element-wise.

```python
def dense_vectorized(A_in, W, B):
    Z = np.matmul(A_in, W) + B
    return sigmoid(Z)
```

- فحص القهوة: $[[200,17]] @ W + [[-1,1,2]] = [[165, -531, 900]]$، sigmoid ← $[[1, 0, 1]]$ (sigmoid(165) بتتقرب لـ 1، وsigmoid(-531) لـ 0).
- NumPy: transpose ‏`A.T`؛ matmul ‏`np.matmul(AT, W)` أو `AT @ W` (الكورس بيستخدم np.matmul).

## قواعد ضرب الـ matrices

- Dot product: ‏$[1,2] \cdot [3,4] = 3 + 8 = 11$. وكمان $z = \vec{a}^T \vec{w}$ (الـ transpose بينيّم column vector على جنبه).
- Vector x matrix: ‏$[1,2]$ مع أعمدة $W$ ‏$[3,4]$ و$[5,6]$ ← $[11, 17]$ (dot مع كل عمود).
- Matrix x matrix: ‏$Z_{ij}$ = صف $i$ من أول matrix dot عمود $j$ من التانية. شوف الـ matrix كأعمدة، والـ transpose بتاعها كصفوف.
- مثال: صفوف $A^T$ ‏$[1,2]$ و$[-1,-2]$؛ أعمدة $W$ ‏$[3,4]$ و$[5,6]$ ← $A^T W = [[11, 17], [-11, -17]]$.
- قاعدة الشكل: $(m \times n) @ (n \times p) = (m \times p)$. الأبعاد الداخلية لازم تتطابق (الـ dot products محتاجة أطوال متساوية)؛ المخرج بياخد الأبعاد الخارجية. مثلاً $(3 \times 2) @ (2 \times 4) = (3 \times 4)$.
- فحوصات الفيديو: $Z_{11} = 11$، و$Z_{32} = [0.1,0.2]\cdot[5,6] = 1.7$، و$Z_{23} = [-1,-2]\cdot[7,8] = -23$.

## نقاش AGI

- ANI (ضيق: مهمة واحدة، قيمة ضخمة دلوقتي) مقابل AGI (أي حاجة إنسان يقدر يعملها). تقدم ANI مش معناه تقدم AGI؛ الخلط بينهم بيخلق ضجة.
- محاكاة المخ طريق صعب: الـ artificial neurons أبسط بكتير من الحقيقية، وإحنا بالعافية فاهمين المخ.
- فرضية الـ learning algorithm الواحد: نفس نسيج المخ بيتعلم يشوف/يسمع/يحس حسب الـ data المدخلة (auditory cortex أعيد توصيله لصور فاتعلم يشوف). المخ plastic؛ يمكن algorithm واحد/قليل ورا الذكاء. غير مثبت، والجدول الزمني مجهول.
