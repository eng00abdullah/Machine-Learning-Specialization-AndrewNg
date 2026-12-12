# Cheat Sheet - Week 02: Neural Network Training

الكورس: Advanced Learning Algorithms (Andrew Ng, Coursera)

## التدريب في TensorFlow: تلات خطوات

```python
model = Sequential([
    Dense(units=25, activation="relu"),
    Dense(units=15, activation="relu"),
    Dense(units=1,  activation="sigmoid"),
])
model.compile(loss=BinaryCrossentropy())   # step 2: loss
model.fit(X, y, epochs=100)                # step 3: train
```

1. حدد الـ model (المعمارية = إزاي الخرج بيتحسب، forward prop).
2. Compile بـ loss؛ الـ cost $J(W,B)$ = متوسط الـ loss على $m$ مثال.
3. Fit: صغّر $J$ على كل الـ parameters. `epochs` = عدد خطوات خوارزمية التعلم.

نفس وصفة logistic regression: حدد $f(\vec{x})$، حدد loss/cost، صغّر.

## الـ losses

- Binary classification: $\text{loss}=-y\log f(\vec{x})-(1-y)\log(1-f(\vec{x}))$ = `BinaryCrossentropy`.
- Regression: $\tfrac12(f(\vec{x})-y)^2$ = `MeanSquaredError`.
- Multiclass: $\text{loss}=-\log a_y$ = `SparseCategoricalCrossentropy` (categorical: $y$ فئة؛ sparse: فئة واحدة بالظبط لكل مثال).
- الموصى بيه: طبقة خرج linear + `from_logits=True` — TensorFlow بيعيد ترتيب تعبير الـ loss لتقليل تقريب floating-point (بيتجنب $e^z$ الضخم / $e^{-z}$ الصغير). الـ model بيطلع logits $z$، مش احتمالات؛ طبّق sigmoid/softmax بنفسك للاحتمالات.

## تحديث gradient descent

$$w^{[l]}_j \leftarrow w^{[l]}_j - \alpha\,\frac{\partial J(W,B)}{\partial w^{[l]}_j}$$

المشتقات بتتحسب بـ backpropagation جوه `fit`.

## Activation functions

$$g(z)=\frac{1}{1+e^{-z}}\ \text{(sigmoid)}, \qquad g(z)=\max(0,z)\ \text{(ReLU)}, \qquad g(z)=z\ \text{(linear)}$$

اختيار طبقة الخرج حسب $y$: binary → sigmoid؛ regression بأي إشارة → linear؛ regression غير سالب → ReLU.
الـ hidden layers: **ReLU افتراضياً**. أرخص من sigmoid ومسطح شمال بس (sigmoid مسطح الناحيتين → gradients صغيرة → تعلم بطيء). غيرها موجود: tanh وLeakyReLU وswish.

Linear في كل حتة بينهار: $a_2=w_2(w_1x+b_1)+b_2=(w_2w_1)x+(w_2b_1+b_2)=wx+b$ = linear regression. Hidden خطي + خرج sigmoid = logistic regression. متستخدمش linear في hidden layers أبداً.

## Multiclass وsoftmax

Multiclass: $y\in\{1,\dots,N\}$، قدّر $P(y=j)$ لكل $j$. Softmax regression (بيعمم logistic؛ $N=2$ بيرجعله):

$$z_j=\vec{w}_j\cdot\vec{x}+b_j, \qquad a_j=\frac{e^{z_j}}{\sum_{k=1}^{N}e^{z_k}}, \qquad \sum_j a_j=1, \qquad \text{loss}=-\log a_y$$

طبقة خرج softmax: $N$ output unit؛ كل $a_j$ بيعتمد على **كل** الـ $z$ (عكس sigmoid/ReLU/linear، عنصر عنصر). الأرقام: 25 → 15 → 10 softmax units.

Multi-label (اختياري): كذا label مرة واحدة، $\vec{y}$ vector (عربية/أتوبيس/ماشي). Network واحدة، sigmoid لكل output unit؛ الخرج مش لازم مجموعه 1. أو networks منفصلة.

## Adam optimizer

Adaptive Moment Estimation. Learning rate منفصل $\alpha_j$ لكل parameter: نفس الاتجاه على طول → كبّر $\alpha_j$؛ تذبذب → صغّر $\alpha_j$. بيصلح الخطوات الصغيرة أوي وتذبذب الوادي. لسه حدد معدل عالمي ابتدائي (مثلاً $10^{-3}$)، جرّب كام قيمة؛ أمتن من gradient descent. القياسي فعلياً.

```python
model.compile(loss=..., optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
```

## Convolutional layers

Dense: الـ unit بيشوف كل activations اللي قبله. Convolutional: الـ unit بيشوف نافذة محدودة بس. أسرع، غالباً data أقل / overfitting أقل. EKG: 100 input → 9 units بيشوفوا نوافذ 20 ($x_1$–$x_{20}$، $x_{11}$–$x_{30}$، ...، $x_{81}$–$x_{100}$) → 3 units بيشوفوا 5 activations كل واحد → sigmoid output. كذا conv layer = CNN. أنواع layers جديدة (transformer وLSTM وattention) بحث نشط.

## حدس المشتقات وbackprop (اختياري)

المشتقة: $w$ يزيد $\epsilon$ صغيرة ⇒ $J$ يزيد $k\epsilon$؛ $k=\partial J/\partial w$. $J=w^2$: المشتقة $2w$ (6 عند $w=3$، 4 عند $w=2$، $-6$ عند $w=-3$). $w^3\to3w^2$، $w\to1$، $1/w\to-1/w^2$. ميل خط المماس. ترميز الجزئية $\partial/\partial w_i$ مستخدم على طول.

Computation graph: forward prop شمال ليمين بيحسب $J$؛ backprop يمين لشمال بيحسب المشتقات، بيعيد استخدام الوسائط (قاعدة السلسلة). مثال $x=-2,y=2,w=2,b=8$: $c=-4,a=4,d=2,J=2$؛ $\partial J/\partial d=\partial J/\partial a=\partial J/\partial c=\partial J/\partial b=2$، $\partial J/\partial w=-4$. التكلفة $\approx n+p$ خطوة ضد $n\times p$ لزق كل parameter ($n=10^4,p=10^5$: $1.1\times10^5$ ضد $10^9$). الـ frameworks بتأتمت ده: autodiff.
