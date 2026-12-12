# الـ Feature scaling part 2

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 6 من 14 (4 دقايق) — النسخة الإنجليزي: [[06 - Feature scaling part 2]]

## تلات طرق للـ scaling

المثال اللي شغالين عليه: $x_1$ = الحجم، 300 لـ 2,000، المتوسط $\mu_1 = 600$، والـ standard deviation $\sigma_1 = 450$. و$x_2$ = أوض النوم، 0 لـ 5، المتوسط $\mu_2 = 2.3$، و$\sigma_2 = 1.4$.

**1. القسمة على الـ maximum**

$$x_1 \leftarrow \frac{x_1}{2000} \;\; \text{(ranges about 0.15 to 1)}, \qquad x_2 \leftarrow \frac{x_2}{5} \;\; \text{(ranges 0 to 1)}$$

**2. Mean normalization** — توسيط الـ feature حوالين الصفر:

$$x_j \leftarrow \frac{x_j - \mu_j}{\text{max} - \text{min}}$$

$x_1$: $(x_1 - 600)/(2000 - 300)$ بتتراوح حوالي $-0.18$ لـ $0.82$. و$x_2$: $(x_2 - 2.3)/5$ بتتراوح حوالي $-0.46$ لـ $0.54$. دلوقتي الـ features فيها قيم سالبة وموجبة، تقريباً بين $-1$ و$+1$.

**3. Z-score normalization** — اطرح المتوسط واقسم على الـ standard deviation $\sigma$:

$$x_j \leftarrow \frac{x_j - \mu_j}{\sigma_j}$$

$x_1$: $(x_1 - 600)/450$ بتتراوح حوالي $-0.67$ لـ $3.1$. و$x_2$: $(x_2 - 2.3)/1.4$ بتتراوح حوالي $-1.6$ لـ $1.9$. (مش محتاج تعرف الـ standard deviation إيه في الكورس ده؛ استخدم الصيغة بس.)

نفس الداتا قبل الـ scaling، وبعد الـ mean normalization، وبعد الـ z-score normalization:

![](../Charts/chart-scaling-methods.png)

## قاعدة عملية

استهدف كل feature تتراوح تقريباً من $-1$ لـ $+1$. ودي قاعدة مرنة: $-3$ لـ $+3$ تمام، و$-0.3$ لـ $+0.3$ تمام، و0 لـ 3 تمام، و$-2$ لـ $+0.5$ تمام.

اعمل rescaling لما الـ feature تبقى بعيدة عن المنطقة دي: $-100$ لـ $+100$ كبيرة أوي، و$-0.001$ لـ $+0.001$ صغيرة أوي، وحرارة مريض من 98.6 لـ 105 فهرنهايت حوالين 100، ودي كبيرة مقارنة بالـ features المتحجمة وبتبطّأ الـ gradient descent.

تقريباً مفيش ضرر أبداً من إعادة التحجيم. لو شاكك، اعملها وخلاص.

## جرّب بنفسك

1. feature بتتراوح 0 لـ 10,000 ومتوسطها 4,000. اكتب نسختها الـ mean-normalized وrange بتاعها.
2. أنهي من دول محتاج rescaling: 0 لـ 3، $-100$ لـ $100$، $-0.001$ لـ $0.001$، $-2$ لـ $0.5$؟

## لينكات

- اللي قبله: [[05 - Feature scaling part 1 - عربي]]
- اللي بعده: [[07 - Checking gradient descent for convergence - عربي]]
