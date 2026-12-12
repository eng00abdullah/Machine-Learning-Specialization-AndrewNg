# Matrix multiplication

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 15 من 17 (9 دقايق، اختياري) — النسخة الإنجليزي: [[15 - Matrix multiplication]]

## Dot product لـ vectors اتنين

اضرب العناصر المقابلة واجمعهم. لـ $\vec{a} = [1, 2]$ و$\vec{w} = [3, 4]$:

$$z = \vec{a} \cdot \vec{w} = 1 \times 3 + 2 \times 4 = 3 + 8 = 11$$

بشكل عام، اضرب العناصر الأولى في بعض، والتانية في بعض، وهكذا، بعدين اجمع كل النواتج.

## Transpose: column vector يبقى row vector

**Transpose** الـ vector بينيّم عناصره على جنبها: column vector ‏$\vec{a} = [1, 2]$ يبقى row vector ‏$\vec{a}^T$، matrix ‏1×2. بعدين

$$z = \vec{a}^T \vec{w}$$

هو نفس حساب الـ dot product ‏$\vec{a} \cdot \vec{w}$ بالظبط — طريقتين لكتابة نفس الحاجة. ده مفتاح فهم ضرب الـ matrices.

## Vector × matrix

خد $\vec{a}^T = [1, 2]$ ‏(1×2) وmatrix ‏2×2 اسمها $W$ أعمدتها $\vec{w}_1 = [3, 4]$ و$\vec{w}_2 = [5, 6]$، يعني $W = \begin{bmatrix} 3 & 5 \\ 4 & 6 \end{bmatrix}$. بعدين $Z = \vec{a}^T W$ عبارة عن matrix ‏1×2:

- أول عنصر: $\vec{a}^T$ dot أول عمود في $W$ = $1 \times 3 + 2 \times 4 = 11$.
- تاني عنصر: $\vec{a}^T$ dot تاني عمود في $W$ = $1 \times 5 + 2 \times 6 = 17$.

$$Z = [11,\ 17]$$

## Matrix × matrix

الـ matrix مجرد vectors متكدسة في أعمدة. خلي $A$ أعمدتها $\vec{a}_1 = [1, 2]$ و$\vec{a}_2 = [-1, -2]$. الـ transpose بينيّم كل عمود على جنبه، واحد واحد: $A^T$ صفوفها $\vec{a}_1^T = [1, 2]$ و$\vec{a}_2^T = [-1, -2]$.

طريقة مفيدة للتفكير: شوف الـ matrix كـ **أعمدتها** متجمعة؛ وشوف الـ matrix الـ transposed كـ **صفوفها** متجمعة.

لحساب $Z = A^T W$، اعمل حساب vector×matrix مرة لكل صف في $A^T$:

- صف 1: $[1, 2]$ مع $W$ ← $[11, 17]$ (زي فوق).
- صف 2: $[-1, -2]$ مع $W$ ← أول عنصر $(-1)(3) + (-2)(4) = -11$؛ تاني عنصر $(-1)(5) + (-2)(6) = -17$.

$$A^T W = \begin{bmatrix} 11 & 17 \\ -11 & -17 \end{bmatrix}$$

فضرب الـ matrices عبارة عن dot products كتير بين vectors، مرتبة لبناء المخرج $Z$ عنصر عنصر. الفيديو الجاي: القواعد العامة ومتطلبات الأشكال. (و`week01_code.py` بيتحقق من كل الأرقام دي.)

## جرّب بنفسك

1. احسب $[2, -1] \cdot [3, 5]$ بإيدك.
2. في $A^T W$، أنهي صف في $A^T$ وأنهي عمود في $W$ بيطلعوا العنصر اللي في صف 2 عمود 1 من $Z$؟

## لينكات

- اللي قبله: [[14 - How neural networks are implemented efficiently - عربي]]
- اللي بعده: [[16 - Matrix multiplication rules - عربي]]
