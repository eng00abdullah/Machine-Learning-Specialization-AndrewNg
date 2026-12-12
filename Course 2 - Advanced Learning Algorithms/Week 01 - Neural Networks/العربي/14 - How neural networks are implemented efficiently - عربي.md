# How neural networks are implemented efficiently

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 14 من 17 (4 دقايق، اختياري) — النسخة الإنجليزي: [[14 - How neural networks are implemented efficiently]]

## الـ vectorization هي سبب توسع الـ deep learning

سبب من أسباب قدرة الباحثين على تكبير الـ neural networks في العقد اللي فات: الـ neural networks ممكن تتعمل **vectorized** — تتنفذ بكفاءة عالية باستخدام **matrix multiplications**. Hardware الحوسبة المتوازية، بما فيه الـ GPUs وبعض إمكانيات الـ CPU، ممتاز في ضرب matrices كبيرة. من غير ده، الـ deep learning مكانش هيبقى قريب من نجاحه وحجمه الحالي.

## من for-loop لـ matmul

Function الـ `dense` بالـ for-loop من فيديو 12 بتحسب activations القهوة التلاتة unit بـ unit (المخرج: 1 و0 و1). النسخة الـ vectorized بتخلي كل حاجة matrix ‏2D — المدخل $A_{in}$ ‏(1×2، أقواس مضاعفة زي TensorFlow)، و$W$ زي ما هي، و$B$ عبارة عن matrix ‏1×3 — وبتستبدل الـ loop كله بسطرين:

```python
def dense_vectorized(A_in, W, B):
    Z = np.matmul(A_in, W) + B   # matrix multiplication, then add B
    A_out = sigmoid(Z)           # activation applied element-wise
    return A_out
```

- **`np.matmul`** هي طريقة NumPy لضرب matrices اتنين.
- $Z = A_{in} W + B$ بيحسب قيم $z$ لكل الـ units مرة واحدة.
- الـ sigmoid ‏$g$ بعدين بتتطبق **element-wise** على الـ matrix ‏$Z$.
- كل كمية — $A_{in}$ و$W$ و$B$ و$Z$ و$A_{out}$ — دلوقتي 2D array (matrix).

ده تنفيذ كفء جداً لخطوة forward-prop واحدة في dense layer. و`week01_code.py` بيشغّل النسختين وبيتأكد إنهم متفقين.

## Matmul بيعمل إيه أصلاً؟

الفيديوهين الاختياريين الجايين بيشرحوا ضرب الـ matrices نفسه. لو عارف vectors وmatrices وtransposes وضرب matrices من الجبر الخطي، تقدر تعديهم بسرعة وتروح لآخر فيديو، اللي بيربط matmul بالتنفيذ الـ vectorized ده.

## جرّب بنفسك

1. إيه اللي بيستبدل الـ for-loop في الـ dense layer الـ vectorized، وليه أسرع؟
2. في النسخة الـ vectorized، شكل كل كمية ($A_{in}$ و$W$ و$B$ و$Z$ و$A_{out}$) إيه في مثال القهوة؟

## لينكات

- اللي قبله: [[13 - Is there a path to AGI - عربي]]
- اللي بعده: [[15 - Matrix multiplication - عربي]]
