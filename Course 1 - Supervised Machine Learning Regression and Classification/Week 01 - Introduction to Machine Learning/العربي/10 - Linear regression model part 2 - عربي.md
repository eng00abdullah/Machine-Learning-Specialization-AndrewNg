# الـ Linear regression model part 2

الكورس: Supervised Machine Learning: Regression and Classification — الأسبوع 1: Introduction to Machine Learning
الفيديو 10 من 20 (6 دقايق) — النسخة الإنجليزي: [[10 - Linear regression model part 2]]

## الـ supervised learning بيشتغل إزاي؟

بتدّي الـ training set (الـ input features اللي هي $x$ والـ output targets اللي هي $y$) للـ learning algorithm. هو بيطلع function اسمها $f$ — تاريخياً كانت بتتسمى hypothesis، وهنا هنسميها **الموديل** بس. لما تديله input جديد $x$، الـ $f$ بيطلع تنبؤ:

$$\hat{y} = f(x)$$

$\hat{y}$ (y-hat) هو التقدير؛ و$y$ لوحدها هي قيمة الـ target الحقيقية في الـ training set. ممكن يتساووا وممكن لأ — بيت العميلة سعره الحقيقي مش معروف لحد ما يتباع.

## تمثيل f كخط مستقيم

$$f_{w,b}(x) = wx + b$$

$w$ و$b$ أرقام؛ قيمهم هي اللي بتحدد التنبؤ. اللي تحت ده بس بيقول إن $f$ معتمدة على $w$ و$b$؛ وغالباً بيتحذف وبتتكتب ببساطة $f(x) = wx + b$.

ليه خط مش منحنى؟ الخط بسيط وسهل التعامل معاه، وهو الأساس للموديلات الـ non-linear الأعقد بعدين.

الموديل ده اسمه **linear regression with one variable** — input feature واحدة $x$ (مساحة البيت). الاسم الشيك **univariate linear regression** (uni يعني واحد، وvariate يعني متغير). وبعدين هتيجي النسخة اللي فيها features كتير: أوض نوم وحمامات وغيرها.

## الخطوة الأساسية الجاية

عشان ده يشتغل محتاج **cost function**: طريقة تقيس بيها الموديل شغال كويس قد إيه عشان تحسّنه. ده الفيديو الجاي، والفكرة دي من أكتر الأفكار عمومية في الـ ML — بتستخدم في linear regression وفي تدريب أحدث موديلات AI.

## جرّب بنفسك

1. إيه الفرق بين $y$ و$\hat{y}$؟
2. $w$ و$b$ بيتحكموا في إيه في $f_{w,b}(x) = wx + b$؟

## لينكات

- اللي قبله: [[09 - Linear regression model part 1 - عربي]]
- اللي بعده: [[11 - Cost function formula - عربي]]
