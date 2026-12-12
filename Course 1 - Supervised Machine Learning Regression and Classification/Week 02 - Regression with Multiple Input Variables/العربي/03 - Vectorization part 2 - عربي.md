# الـ Vectorization part 2

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 3 من 14 (8 دقايق) — النسخة الإنجليزي: [[03 - Vectorization part 2]]

## ليه الكود الـ vectorized أسرع

الـ for loop على $j = 0$ لحد $15$ بيعمل الضرب واحد واحد: الأول index 0، وبعدين index 1، وهكذا، 16 خطوة ورا بعض.

العملية الـ vectorized في NumPy بتاخد كل قيم $\vec{w}$ و$\vec{x}$ وتضرب كل زوج **في نفس الوقت، بالتوازي**، وبعدين تجمع النتايج بـ hardware متخصص. نفس الرياضيات، وقت أقل بكتير.

الـ loop المتسلسل قدام العملية الـ vectorized المتوازية:

![](../Charts/chart-vectorization.png)

ده بيفرق أكتر مع الداتا الكبيرة والموديلات الكبيرة، وهو بالظبط مكان الـ machine learning. الـ vectorization خطوة أساسية عشان الـ algorithms تكبر وتشتغل على داتا ضخمة.

## مثال: تحديث 16 parameter

افترض عندك 16 parameter في $\vec{w}$ و16 مشتقة متخزنة في vector $\vec{d}$، وعاوز $w_j := w_j - 0.1 \, d_j$ لكل $j$ (هنسيب $b$ في المثال ده).

من غير vectorization:

```python
for j in range(16):
    w[j] = w[j] - 0.1 * d[j]
```

بالـ vectorization، سطر واحد، الـ 16 تحديث بالتوازي:

```python
w = w - 0.1 * d
```

مع 16 feature فرق السرعة صغير. مع آلاف الـ features وداتا تدريب كبيرة، ممكن يكون الفرق بين كود يخلص في دقيقة ولا اتنين وكود ياخد ساعات.

## جرّب بنفسك

1. اكتب `for j in range(n): w[j] = w[j] - alpha * d[j]` بصيغة vectorized.
2. ليه مكسب السرعة بيكبر لما $n$ والداتا يكبروا؟

## لينكات

- اللي قبله: [[02 - Vectorization part 1 - عربي]]
- اللي بعده: [[04 - Gradient descent for multiple linear regression - عربي]]
