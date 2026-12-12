# 05 - Regularization and bias variance

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 5 من 17 (9 دقايق) — النسخة الإنجليزي: [[05 - Regularization and bias variance]]

## الطرفين بتوع lambda

خد polynomial من الدرجة الرابعة معموله fit بـ regularization. و$\lambda$ بيتحكم في الموازنة بين إن الـ parameters $\vec{w}$ تفضل صغيرة وإنك تظبط على الـ training data كويس.

- $\lambda$ كبير جداً، قول $\lambda=10{,}000$: الـ algorithm مضغوط جامد يخلي $w_1,w_2,\dots$ قريبين من صفر، فـ $f(x)\approx b$، يعني تقريباً ثابت. High bias وunderfitting و$J_{train}$ كبير.
- $\lambda=0$: ما فيش regularization خالص، المنحنى المتعرج من الدرجة الرابعة اللي بيعمل overfitting. $J_{train}$ صغير بس $J_{cv}$ كبير، $J_{cv}\gg J_{train}$. High variance.
- $\lambda$ في النص: على أمل يبقى مظبوط، بـ $J_{train}$ صغير و$J_{cv}$ صغير.

## اختيار lambda بـ cross-validation

نفس خطوات اختيار الدرجة $d$. جرّب مجموعة قيم، اعمل fit على الـ training set لكل واحدة، وقارن $J_{cv}$:

$$\lambda = 0,\; 0.01,\; 0.02,\; 0.04,\; \dots \text{ (بنضاعف)} \dots,\; \approx 10$$

ده بيديك parameters من $\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}$ لحد $\vec{w}^{\langle 12\rangle},b^{\langle 12\rangle}$ وأخطاء الـ cross-validation بتاعتهم $J_{cv}(\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}),\dots,J_{cv}(\vec{w}^{\langle 12\rangle},b^{\langle 12\rangle})$. اختار $\lambda$ بأقل $J_{cv}$، افترض $\vec{w}^{\langle 5\rangle},b^{\langle 5\rangle}$، استخدم الـ parameters دي، واعلن $J_{test}(\vec{w}^{\langle 5\rangle},b^{\langle 5\rangle})$ كتقدير للـ generalization error.

## الأخطاء بتتحرك إزاي مع lambda

ارسم ضد $\lambda$. على الشمال ($\lambda$ قريب من صفر) الموديل بيعمل overfitting: $J_{train}$ صغير و$J_{cv}$ كبير. على اليمين ($\lambda=10{,}000$) بيعمل underfitting: الخطأين عاليين. كل ما $\lambda$ يكبر، وزن أكبر بيروح لإن $\vec{w}$ تفضل صغيرة ووزن أقل للظبط على الـ training set، فـ $J_{train}$ بيميل يزيد. و$J_{cv}$ على شكل U، عالي عند الطرفين وأقل حاجة عند $\lambda$ في النص. الـ cross-validation بيجرّب قيم $\lambda$ كتير وبيختار واحدة قريبة من القاع ده.

الرسم اللي تحت بيوري $J_{train}$ بيزيد مع $\lambda$ بينما $J_{cv}$ بينزل عند قيمة في النص.

![](../Charts/chart-regularization-lambda.png)

قارن برسم الفيديو اللي فات ضد الدرجة $d$: الاتنين شبه صورة مراية لبعض. مع الدرجة، الـ underfitting كان على الشمال والـ overfitting على اليمين؛ مع $\lambda$، الـ high variance على الشمال والـ high bias على اليمين. في الحالتين، الـ cross-validation بيختار قيمة كويسة.

السؤال الجاي: "عالي" و"أعلى بكتير" معناهم إيه بالظبط لـ $J_{train}$ و$J_{cv}$؟ ده محتاج baseline level of performance، الفيديو الجاي.

## جرّب بنفسك

1. بـ $\lambda=10{,}000$ على polynomial من الدرجة الرابعة، $f(x)$ شكله إيه تقريباً، وده high bias ولا high variance؟
2. جرّبت $\lambda=0, 0.01, 0.02, 0.04, \dots$ بتضاعف لحد حوالي 10. أنهي مجموعة تستخدمها تختار $\lambda$، وأنهي مجموعة تستخدمها تعلن الخطأ الأخير؟

## لينكات

- اللي قبله: [[04 - Diagnosing bias and variance - عربي]]
- اللي بعده: [[06 - Establishing a baseline level of performance - عربي]]
