# الـ Vectorization part 1

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 2 من 14 (6 دقايق) — النسخة الإنجليزي: [[02 - Vectorization part 1]]

## الـ vectorization إيه

الـ **vectorization** يعني تكتب الحساب كعمليات على vectors كاملة بدل عنصر عنصر. ليها فايدتين:

1. الكود بيبقى أقصر بكتير وأسهل في القراية.
2. بيشتغل أسرع بكتير، لأن NumPy بيستخدم الـ hardware المتوازي في الـ CPU بتاعك (أو GPU) من ورا الكواليس.

بنستخدم **NumPy**، المكتبة الرقمية الأساسية في Python والـ machine learning. وخلي بالك Python بيعد من 0: لو $n = 3$، الـ indices في الرياضيات $w_1, w_2, w_3$ بيبقوا `w[0]` و`w[1]` و`w[2]` في الكود.

## تلات طرق لحساب التنبؤ

الرياضيات: $f_{\vec{w},b}(\vec{x}) = \sum_{j=1}^{n} w_j x_j + b$.

طريقة 1، مكتوبة بالإيد — مستحيلة لو $n$ بقت 100 أو 100,000:

```python
f = w[0]*x[0] + w[1]*x[1] + w[2]*x[2] + b
```

طريقة 2، for loop — أقصر، بس لسه مش vectorized، فلسه بطيئة:

```python
f = 0
for j in range(n):        # j goes 0, 1, ..., n-1 (n not included)
    f += w[j] * x[j]
f += b
```

طريقة 3، vectorized — سطر واحد، وسريعة:

```python
f = np.dot(w, x) + b
```

`np.dot(w, x)` هي الـ dot product الـ vectorized. لما $n$ تبقى كبيرة بتبقى أسرع بكتير من الـ loop، لأن الضرب بيحصل بالتوازي بدل واحد ورا التاني.

## جرّب بنفسك

1. في Python، `range(n)` بيدّي قيم إيه لو $n = 3$؟ وليه الـ loop مش بيستخدم $j = 3$؟
2. أنهي نسخة من التلاتة هتستخدمها لو عندك $n = 100{,}000$ feature، وليه؟

## لينكات

- اللي قبله: [[01 - Multiple features - عربي]]
- اللي بعده: [[03 - Vectorization part 2 - عربي]]
