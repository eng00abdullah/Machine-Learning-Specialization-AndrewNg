# TensorFlow implementation of content-based filtering

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 2: Recommender Systems
الفيديو 12 من 15 (5 دقايق) — النسخة الإنجليزي: [[12 - TensorFlow implementation of content-based filtering]]

الـ practice lab فيه الكود كامل؛ الفيديو القصير ده بيعدي على القطع الأساسية لبناء موديل الـ content-based filtering في TensorFlow/Keras.

## شبكتين صغيرين

الموديل فيه user network وitem network (للأفلام). كل واحدة مجرد `Sequential` من طبقات dense، زي الشبكات اللي شفناها قبل كده في التخصص. الطبقات المخفية بتستخدم ReLU، وهي الـ activation الافتراضية عندنا، وآخر طبقة فيها 32 وحدة، فكل شبكة بتطلع vector من 32 رقم: $v_u$ للمستخدم و$v_m$ للفيلم.

```python
user_network = tf.keras.Sequential([
    tf.keras.layers.Dense(hidden_units_1, activation='relu'),
    tf.keras.layers.Dense(hidden_units_2, activation='relu'),
    tf.keras.layers.Dense(32),
])

item_network = tf.keras.Sequential([
    tf.keras.layers.Dense(hidden_units_1, activation='relu'),
    tf.keras.layers.Dense(hidden_units_2, activation='relu'),
    tf.keras.layers.Dense(32),
])
```

## إدخال الـ features والـ normalization

بعد كده بنقول لـ Keras الـ features هتمشي إزاي في الشبكتين. الـ user features بتعدي في الـ user network وتطلع $v_u$، وبعدين خطوة زيادة بتعمل normalize لـ $v_u$ عشان طوله (الـ L2 norm بتاعه) يبقى 1 بالظبط. ونفس الكلام في ناحية الـ item: الـ item features بتعدي في الـ item network وتطلع $v_m$، وده كمان بيتنورملايز لطول 1. خطوة الـ normalization دي ما اتقالتش في الفيديوهات اللي فاتت، بس بتخلي الخوارزمية تشتغل أحسن شوية عملياً.

```python
user_input = tf.keras.layers.Input(shape=(num_user_features,))
vu = user_network(user_input)
vu = tf.keras.layers.Lambda(
    lambda x: tf.linalg.l2_normalize(x, axis=1))(vu)

item_input = tf.keras.layers.Input(shape=(num_item_features,))
vm = item_network(item_input)
vm = tf.keras.layers.Lambda(
    lambda x: tf.linalg.l2_normalize(x, axis=1))(vm)
```

## الـ dot product والموديل كله

التنبؤ هو الـ dot product $v_u \cdot v_m$. Keras عندها طبقة مخصوصة لكده، `tf.keras.layers.Dot`، بدل طبقات الـ `Dense` اللي فوق. وفي الآخر بنعلن الموديل كله: الـ inputs هي الـ user features والـ item features، والـ output هو الـ dot product ده. والتدريب بيستخدم mean squared error cost، زي قبل كده.

```python
output = tf.keras.layers.Dot(axes=1)([vu, vm])

model = tf.keras.Model(
    inputs=[user_input, item_input], outputs=output)
model.compile(optimizer=...,  # optimizer set in the lab
              loss=tf.keras.losses.MeanSquaredError())
```

هو ده كل الـ syntax الجديد فعلاً: شبكتين `Sequential` بيخلصوا بـ 32 وحدة، و`l2_normalize` على الـ vectorين، وطبقة `Dot` للتنبؤ، و`Model` بيربط الـ inputين بالـ output الواحد. الـ lab بيجمع القطع دي في التنفيذ الشغال.

## جرّب بنفسك

1. ليه آخر طبقة في الشبكتين لازم يبقى فيها نفس عدد الوحدات (32 هنا)؟ إيه اللي هيبوظ لو الـ user network طلعت 32 رقم والـ item network طلعت 16؟
2. أنهي طبقة بتحسب التنبؤ، وإيه الـ cost function اللي بتستخدم في تدريب الموديل؟

## لينكات

- اللي قبله: [[11 - Ethical use of recommender systems - عربي]]
- اللي بعده: [[13 - Reducing the number of features - عربي]]
