# الـ Choosing the learning rate

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 2: Regression with Multiple Input Variables
الفيديو 8 من 14 (7 دقايق) — النسخة الإنجليزي: [[08 - Choosing the learning rate]]

## قراية الـ learning curves الوحشة

- **$J$ أوقات يزيد وأوقات ينقص:** علامة واضحة إن الـ gradient descent مش شغال. غالباً $\alpha$ كبير أوي، فكل خطوة بتعدي الـ minimum وتقع أعلى على الناحية التانية. الحل: $\alpha$ أصغر.
- **$J$ بيزيد باستمرار كل iteration:** غالباً برضه $\alpha$ كبير أوي، بس ممكن يكون bug. الـ bug الكلاسيكي: التحديث بزائد بدل ناقص، $w_1 := w_1 + \alpha \frac{\partial J}{\partial w_1}$، وده بيمشي بعيد عن الـ minimum. التحديث لازم يطرح.

## نصيحة debugging

مع $\alpha$ صغير كفاية، التنفيذ الصح بينقص $J$ في **كل** iteration. فلو الـ gradient descent بيتصرف غلط، حط $\alpha$ رقم صغير جداً وشوف: لو $J$ لسه بيزيد أوقات، يبقى فيه bug في الكود. الـ $\alpha$ الصغير ده للـ debugging بس، بطيء أوي للتدريب الحقيقي.

## إزاي تختار alpha

صغير أوي يعني convergence بطيء جداً؛ كبير أوي يعني مفيش convergence. فجرّب range من القيم، تقريباً **كل واحدة 3 أضعاف اللي قبلها**:

$$\alpha = 0.001,\; 0.003,\; 0.01,\; 0.03,\; 0.1,\; \dots$$

لكل قيمة، شغّل الـ gradient descent شوية iterations وارسم $J$ قدام عدد الـ iterations. دور على قيمة صغيرة أوي وواحدة كبيرة أوي، وبعدين اختار أكبر $\alpha$ لسه بينقص $J$ بسرعة وباستمرار، أو حاجة أصغر منها بشوية.

Learning curves لكام alpha، وشكلين علامات التحذير:

![](../Charts/chart-learning-rate-choice.png)

## جرّب بنفسك

1. جرّبت $\alpha = 0.001, 0.003, 0.01, 0.03, 0.1$. عند $0.1$ الـ cost بيذبذب. هتختار أنهي قيمة تقريباً؟
2. مع $\alpha$ صغير جداً، $J$ لسه بيزيد في بعض الـ iterations. ده بيقولك إيه؟

## لينكات

- اللي قبله: [[07 - Checking gradient descent for convergence - عربي]]
- اللي بعده: [[09 - Feature engineering - عربي]]
