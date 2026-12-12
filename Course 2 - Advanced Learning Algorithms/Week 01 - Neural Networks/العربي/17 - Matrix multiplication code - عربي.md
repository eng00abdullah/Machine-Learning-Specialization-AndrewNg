# Matrix multiplication code

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 17 من 17 (6 دقايق، اختياري) — النسخة الإنجليزي: [[17 - Matrix multiplication code]]

## Matmul في NumPy

بـ $A$ و$W$ كـ 2D NumPy arrays من الأمثلة اللي فاتت:

```python
AT = A.T                  # transpose: columns of A laid out as rows
Z = np.matmul(AT, W)      # matrix multiplication
# equivalently: Z = AT @ W
```

`A.T` هو transpose الـ NumPy. و`np.matmul(AT, W)` بيحسب الناتج؛ و`AT @ W` كتابة بديلة هتشوفها في كود ناس تانية، بس الكورس ده بيستخدم `np.matmul` للوضوح.

## الـ layer الـ vectorized، بأرقام حقيقية

مثال القهوة تاني: المدخل $A^T = [[200, 17]]$ ‏(1×2)، والـ parameters متكدسة في أعمدة مكونة matrix ‏2×3 اسمها $W$، والـ biases عبارة عن matrix ‏1×3 اسمها $B = [[-1, 1, 2]]$. بعدين

$$Z = A^T W + B = [165,\ -531,\ 900]$$

لأن: المدخل dot أول عمود في $W$، زائد $b_1$، يدي 165؛ مع تاني عمود زائد $b_2$ يدي -531؛ مع تالت عمود زائد $b_3$ يدي 900. دول $z^{[1]}_1, z^{[1]}_2, z^{[1]}_3$. تطبيق الـ sigmoid element-wise:

$$A = g(Z) = [g(165),\ g(-531),\ g(900)] = [1,\ 0,\ 1]$$

لأن sigmoid(165) قريبة من 1 جداً (وsigmoid(-531) قريبة من 0 جداً) لدرجة إنهم بيتقربوا لـ 1 و0 بالظبط.

## الكود

```python
def dense_vectorized(A_in, W, B):
    Z = np.matmul(A_in, W) + B
    A_out = sigmoid(Z)        # element-wise
    return A_out
```

ملحوظة تسمية واحدة: في اتفاقية TensorFlow الـ input matrix اسمها `A_in` بدل $A^T$، لأن الأمثلة الفردية بتترتب في **صفوف** الـ matrix ‏$X$ بدل أعمدة $X^T$. نفس الحساب، اسم مختلف.

ده كل التنفيذ الـ vectorized: كام سطر كود، زائد مكسب سرعة ضخم لأن الكمبيوترات الحديثة (خصوصاً الـ GPUs) بتعمل ضرب matrices بكفاءة عالية جداً. ملحوظة Ng: أول مرة فهم واستخدم التنفيذ الـ vectorized، اشتغل أسرع بمراحل من أي حاجة عملها قبل كده.

ده نهاية الأسبوع 1: دلوقتي عارف الـ inference والـ forward propagation، في الرياضيات، وفي TensorFlow، ومن الصفر، وvectorized. الأسبوع الجاي: تدريب neural network.

## جرّب بنفسك

1. ليه $g([165, -531, 900])$ بتطلع $[1, 0, 1]$ بالظبط؟
2. إيه الطريقتين لكتابة ضرب الـ matrices في NumPy، والكورس ده بيستخدم أنهي؟

## لينكات

- اللي قبله: [[16 - Matrix multiplication rules - عربي]]
