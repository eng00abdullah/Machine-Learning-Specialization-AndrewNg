# 03 - Model selection and training cross validation test sets

الكورس: Advanced Learning Algorithms — الأسبوع 3: Advice for Applying Machine Learning
الفيديو 3 من 17 (9 دقايق) — النسخة الإنجليزي: [[03 - Model selection and training cross validation test sets]]

## الطريقة الغلط لاختيار موديل

الـ training error مش تقدير كويس للـ generalization error (الخطأ على أمثلة جديدة)، لأن $\vec{w},b$ اتظبطوا على الـ training set. و$J_{test}$ أحسن، لأن الموديل ما اتدربش عليها. طب ليه ما نختارش درجة الـ polynomial $d$ اللي بتدي أقل $J_{test}$؟ جرّب $d=1,2,\dots,10$، هتاخد parameters من $\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}$ لحد $\vec{w}^{\langle 10\rangle},b^{\langle 10\rangle}$، وافترض إن $d=5$ ادت أقل $J_{test}$.

المشكلة: انت لسه مظبط parameter زيادة، وهو $d$، باستخدام الـ test set. فبقى $J_{test}(\vec{w}^{\langle 5\rangle},b^{\langle 5\rangle})$ تقدير متفائل، غالباً أقل من الـ generalization error الحقيقي، زي ما الـ training error كان متفائل بعد ما ظبطنا $\vec{w},b$ على الـ training set. ما تعملش كده.

## تلات مجموعات: train وcross-validation وtest

قسّم الـ data تلاتة بدل اتنين. بـ 10 أمثلة: 60% training ($m_{train}=6$) و20% cross-validation ($m_{cv}=2$) و20% test ($m_{test}=2$). أمثلة الـ cross-validation هي $(x^{(1)}_{cv},y^{(1)}_{cv}),\dots,(x^{(m_{cv})}_{cv},y^{(m_{cv})}_{cv})$. الـ cross-validation set بتتسمى برضه validation set أو development set أو dev set اختصاراً. نفس الحاجة.

تلات أخطاء، ولا واحد فيهم فيه حد الـ regularization:

$$J_{train}(\vec{w},b)=\frac{1}{2m_{train}}\sum_{i=1}^{m_{train}}\big(f_{\vec{w},b}(x^{(i)})-y^{(i)}\big)^2$$

$$J_{cv}(\vec{w},b)=\frac{1}{2m_{cv}}\sum_{i=1}^{m_{cv}}\big(f_{\vec{w},b}(x^{(i)}_{cv})-y^{(i)}_{cv}\big)^2$$

$$J_{test}(\vec{w},b)=\frac{1}{2m_{test}}\sum_{i=1}^{m_{test}}\big(f_{\vec{w},b}(x^{(i)}_{test})-y^{(i)}_{test}\big)^2$$

و$J_{cv}$ بيتسمى برضه validation error أو dev error. وفي classification، التلاتة عادةً نسبة اللي اتصنفوا غلط.

## خطوات اختيار الموديل

1. اعمل fit لكل مرشح على الـ training set بس: $d=1,\dots,10$ بيديك من $\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}$ لحد $\vec{w}^{\langle 10\rangle},b^{\langle 10\rangle}$.
2. قيّم كل واحد على الـ cross-validation set: $J_{cv}(\vec{w}^{\langle 1\rangle},b^{\langle 1\rangle}),\dots,J_{cv}(\vec{w}^{\langle 10\rangle},b^{\langle 10\rangle})$.
3. اختار الموديل بأقل $J_{cv}$. افترض إنه $d=4$، فاستخدم $\vec{w}^{\langle 4\rangle},b^{\langle 4\rangle}$.
4. دلوقتي بس المس الـ test set، واعلن $J_{test}(\vec{w}^{\langle 4\rangle},b^{\langle 4\rangle})$ كتقدير للـ generalization error.

ده عادل لأن ما فيش حاجة، لا $\vec{w},b$ ولا $d$، اتظبطت على الـ test set.

الرسم اللي تحت بيوري التقسيمة التلاتية وأنهي مجموعة بتستخدم في الـ fitting والاختيار والتقرير الأخير.

![](../Charts/chart-model-selection.png)

نفس الخطوات بتختار معمارية neural network. درّب تلات شبكات للتعرف على الأرقام (صغيرة ومتوسطة وأكبر)، احسب $J_{cv}$ كنسبة أمثلة الـ cross-validation اللي اتصنفت غلط، اختار الأقل (افترض الشبكة التانية)، وبعدين قدّر الـ generalization error على الـ test set.

أفضل ممارسة: خد كل القرارات باستخدام الـ training والـ cross-validation sets بس. ما تبصش على الـ test set وانت لسه بتقرر. قيّم عليها مرة واحدة، في الآخر، بالموديل النهائي.

## جرّب بنفسك

1. جرّبت $d=1$ لحد $d=10$ ولقيت $d=5$ أقل $J_{test}$، فأعلنت الـ $J_{test}$ ده كخطأك المتوقع على data جديدة. ليه الرقم ده غالباً متفائل زيادة؟
2. بـ 1000 مثال متقسمين 60/20/20، كل مجموعة فيها كام مثال، وأنهي مجموعة بتقرر بين تلات أحجام neural network؟

## لينكات

- اللي قبله: [[02 - Evaluating a model - عربي]]
- اللي بعده: [[04 - Diagnosing bias and variance - عربي]]
