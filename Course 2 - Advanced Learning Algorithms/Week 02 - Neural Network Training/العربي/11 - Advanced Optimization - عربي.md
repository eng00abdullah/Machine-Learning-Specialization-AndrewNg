# Advanced Optimization

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 11 من 15 (10 دقايق) — النسخة الإنجليزي: [[11 - Advanced Optimization]]

## Adam: learning rates متكيفة

Gradient descent العادي بيستخدم learning rate واحد $\alpha$ لكل parameter:

$$w_j \leftarrow w_j - \alpha\,\frac{\partial J}{\partial w_j}$$

نوعين فشل: خطوات صغيرة أوي وكلها في نفس الاتجاه (بطء مهدور — تتمنى $\alpha$ أكبر)، أو تذبذب رايح جاي عبر وادي (تتمنى $\alpha$ أصغر).

الرسم اللي تحت بيوري المسارين، والمسار الأنعم اللي طريقة متكيفة بتاخده.

![](../Charts/chart-adam.png)

**Adam** (Adaptive Moment Estimation) بيصلح ده بإنه يحتفظ بـ **learning rate منفصل $\alpha_j$ لكل parameter** — مع $w_1,\dots,w_{10}$ و$b$ دول 11 learning rate. الحدس:

- Parameter بيتحرك في نفس الاتجاه تقريباً على طول → كبّر $\alpha_j$ بتاعه، امش أسرع.
- Parameter بيتذبذب على طول → صغّر $\alpha_j$ بتاعه.

التفاصيل الداخلية بره الكورس ده. في الكود هي argument واحد:

```python
model.compile(
    loss=SparseCategoricalCrossentropy(from_logits=True),
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
)
```

Adam لسه محتاج learning rate عالمي ابتدائي (هنا $10^{-3}$)؛ جرّب كام قيمة، أكبر وأصغر. هو أمتن ضد الاختيار ده من gradient descent، وبيدرّب أسرع بكتير عملياً، وهو الـ optimizer القياسي فعلياً — الافتراضي الآمن.

## جرّب بنفسك

1. إيه نوعين فشل gradient descent اللي Adam بيعالجهم؟
2. Adam بيحتفظ بكام learning rate لـ model فيه 1,000 parameter؟

## لينكات

- اللي قبله: [[10 - Classification with multiple outputs - عربي]]
- اللي بعده: [[12 - Additional Layer Types - عربي]]
