# General implementation of forward propagation

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 12 من 17 (9 دقايق) — النسخة الإنجليزي: [[12 - General implementation of forward propagation]]

## تكديس الـ parameters في matrix

بدل vectors ‏$\vec{w}$ منفصلة لكل neuron، كدّسهم كـ **أعمدة** في matrix واحدة $W$. لـ layer 1 بتاعة القهوة (3 units، كل واحد 2 مدخل)، $W^{[1]}$ عبارة عن 2×3: أول عمود $\vec{w}^{[1]}_1$، التاني $\vec{w}^{[1]}_2$، التالت $\vec{w}^{[1]}_3$. والـ biases بتتكدس في 1D array ‏$\vec{b} = [-1, 1, 2]$.

## Function الـ dense

اكتب function واحدة تنفذ dense layer واحدة: مدخلاتها activations الـ layer اللي قبلها $\vec{a}_{in}$ (ممكن تكون $\vec{a}^{[0]} = \vec{x}$ أو مخرج layer بعدين) والـ parameters ‏$W$ و$\vec{b}$؛ ومخرجها activation vector الـ layer دي.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def dense(a_in, W, b):
    units = W.shape[1]          # number of columns = number of units
    a_out = np.zeros(units)     # initialize output, e.g. [0, 0, 0]
    for j in range(units):
        w = W[:, j]             # j-th column of W = unit j's parameters
        z = np.dot(w, a_in) + b[j]
        a_out[j] = sigmoid(z)
    return a_out
```

خطوة خطوة: `W.shape[1]` هو عدد الأعمدة، يعني عدد الـ units (3 هنا). Array المخرج بيبدأ أصفار بخانة لكل unit. الـ loop بيمشي $j = 0, 1, 2$ (Python بيعد من 0)، بيطلع عمود $j$ من $W$ بـ `W[:, j]`، بيحسب $z = \vec{w} \cdot \vec{a}_{in} + b_j$، وبيخزن $g(z)$. بعد الـ loop، كل قيم الـ activations اتملت.

## ربط الـ layers ورا بعض

الـ forward propagation لـ network كاملة بعد كده مجرد calls متكررة لـ `dense`:

```python
def sequential(x, W1, b1, W2, b2, W3, b3, W4, b4):
    a1 = dense(x, W1, b1)
    a2 = dense(a1, W2, b2)
    a3 = dense(a2, W3, b3)
    a4 = dense(a3, W4, b4)
    f_x = a4
    return f_x
```

لاحظ اتفاقية الحروف الكبيرة من الجبر الخطي: $W$ الكبيرة للـ **matrix**، والصغيرة للـ vectors والـ scalars.

## ليه نتعب، لو TensorFlow موجود؟

حتى وانت بتستخدم مكتبات قوية، معرفة اللي بيحصل تحت الغطا بتخليك أكفأ بكتير في الـ debugging. لما Ng بيشغّل ML algorithms، غالباً مش بتشتغل من أول مرة — والقدرة على التفكير في الكود بيعمل إيه، وإيه ممكن يحتاج تغيير، وإيه غالباً هيشتغل، جزء أساسي من كونك مهندس ML فعال.

ده آخر فيديو كود مطلوب الأسبوع ده. اللي جاي فيديو نقاش عن الـ neural networks والـ AGI، بعدين فيديوهات اختيارية عن التنفيذ الكفء (vectorized).

## جرّب بنفسك

1. في `dense`، ليه عدد الـ units هو `W.shape[1]` مش `W.shape[0]`؟
2. `W[:, j]` بترجع إيه، وتبع أنهي neuron؟

## لينكات

- اللي قبله: [[11 - Forward prop in a single layer - عربي]]
- اللي بعده: [[13 - Is there a path to AGI - عربي]]
