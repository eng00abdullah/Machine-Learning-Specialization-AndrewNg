# Softmax

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 7 من 15 (7 دقايق) — النسخة الإنجليزي: [[07 - Softmax]]

## من logistic لـ softmax

Logistic regression بيحسب $z = \vec{w}\cdot\vec{x}+b$، وبعدين $a_1 = g(z) = P(y=1)$. فكّر فيه إنه بيحسب رقمين: $a_1 = P(y=1)$ و$a_2 = 1-a_1 = P(y=0)$، مجموعهم 1. (سؤال: $P(y=1)=0.71 \Rightarrow P(y=0)=0.29$.)

Softmax regression بيعمم ده لـ $y \in \{1,\dots,N\}$. كل class ليها parameters بتاعتها:

$$z_j = \vec{w}_j\cdot\vec{x} + b_j, \qquad a_j = \frac{e^{z_j}}{\sum_{k=1}^{N} e^{z_k}} = P(y=j \mid \vec{x})$$

بالبناء $a_1+\dots+a_N = 1$. (سؤال: $a_1=0.30, a_2=0.20, a_3=0.15 \Rightarrow a_4=0.35$.) ولما $N=2$، softmax بيقلب logistic regression.

الرسم اللي تحت بيوري softmax بيحوّل الدرجات الخام $z$ لاحتمالات مجموعها 1.

![](../Charts/chart-softmax.png)

## الـ loss

اكتب logistic loss كده: loss $= -\log a_1$ لو $y=1$، و$-\log a_2$ لو $y=0$. Softmax بيحتفظ بنفس الفكرة:

$$\text{loss} = -\log a_y$$

احتمال الـ class الصح بس هو اللي بيدخل. $-\log a_y$ قريب من صفر لما $a_y\approx 1$ وبيكبر بسرعة كل ما $a_y$ يصغر، فالتدريب بيزق احتمال الـ class الصح لفوق. والـ cost $J$ متوسط الـ loss على الـ training set، زي دايماً.

## جرّب بنفسك

1. احسب softmax لـ $z=[2,1,0]$ تقريباً. أنهي class يكسب؟
2. لو $y=3$ و$a_3=0.5$، الـ loss كام؟ ولو $a_3=0.1$؟

## لينكات

- اللي قبله: [[06 - Multiclass - عربي]]
- اللي بعده: [[08 - Neural Network with Softmax output - عربي]]
