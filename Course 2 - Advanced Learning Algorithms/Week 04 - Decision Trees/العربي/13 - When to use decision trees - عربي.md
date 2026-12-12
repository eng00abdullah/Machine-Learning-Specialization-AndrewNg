# When to use decision trees

الكورس: Advanced Learning Algorithms — الأسبوع 4: Decision Trees
الفيديو 13 من 14 (9 دقايق) — النسخة الإنجليزي: [[13 - When to use decision trees]]

## Decision trees وtree ensembles

**نقاط القوة**

- **بيانات tabular (structured)**: لو الـ dataset بتاعتك شكلها spreadsheet عملاقة — حجم البيت، عدد الأوض، الأدوار، عمر البيت — الأشجار مرشح قوي، للـ classification والـ regression، بـ features categorical أو continuous.
- **سريعة في التدريب**: ده مهم لحلقة تطوير الـ ML التكرارية. لو التدريب بياخد دقايق بدل ساعات، تقدر تكرر وتحسن أسرع بكتير.
- **الأشجار الصغيرة قابلة للتفسير**: شجرة واحدة بعشرات النودز ممكن تتطبع وتتقرى. بس قابلية التفسير غالباً مبالغ فيها — ensemble من 100 شجرة كل واحدة بمئات النودز مش مقروءة للبشر فعلاً.

**نقاط الضعف**

- **بيانات unstructured**: الصور والفيديو والصوت والنص مش على شكل spreadsheet، والأشجار مش منصوح بيها هناك.

لو هتستخدم أشجار، استخدم **XGBoost** لأغلب التطبيقات. الـ ensemble بتكلف حسابات أكتر حتة من شجرة واحدة؛ بس بميزانية حسابات مقيدة جداً هتختار الشجرة الواحدة.

## Neural networks

**نقاط القوة**

- بتشتغل على كل أنواع البيانات: tabular وunstructured ومختلطة structured + unstructured. على البيانات الـ tabular، الـ neural networks والأشجار غالباً متنافسين؛ على البيانات الـ unstructured، الـ neural networks مفضلة بوضوح.
- **Transfer learning**: درّب مسبقاً على dataset كبيرة، وبعدين كيّف على الصغيرة بتاعتك — حاسم لما البيانات المعلمة قليلة.
- **أنظمة من موديلات**: neural networks كتير ممكن تتربط وتتدرب مع بعض بالـ gradient descent. الأشجار ممكن تتدرب واحدة واحدة بس.

**نقاط الضعف**

- ممكن تبقى أبطأ في التدريب، خصوصاً الشبكات الكبيرة.

## قاعدة عملية

بيانات شبه الـ spreadsheet: جرّب XGBoost الأول. صور أو صوت أو نص أو بيانات مختلطة، أو لما الـ transfer learning يفرق: neural network.

وده كمان نهاية فيديوهات الكورس: عندك neural networks وdecision trees ونصايح عملية لتطبيق الـ ML. الجاي في الـ specialization هو الـ unsupervised learning، حيث مفيش labels $y$ خالص. وبكلمات الفيديو: may the forest be with you.

## جرّب بنفسك

1. عندك spreadsheet بمواصفات بيوت لتوقع الأسعار، وبشكل منفصل مجموعة صور بيوت للتصنيف. أنهي عيلة خوارزميات لكل واحدة، وليه؟
2. ليه ميزة قابلية التفسير بتاعة الأشجار أضعف للـ random forest منها لشجرة واحدة صغيرة؟

## لينكات

- اللي قبله: [[12 - XGBoost - عربي]]
- اللي بعده: [[14 - Andrew Ng and Chris Manning on Natural Language Processing - عربي]]
