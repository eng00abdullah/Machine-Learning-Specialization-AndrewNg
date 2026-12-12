# Making decisions Policies in reinforcement learning

الكورس: Unsupervised Learning, Recommenders, Reinforcement Learning — الأسبوع 3: Reinforcement Learning
الفيديو 4 من 18 (3 دقايق) — النسخة الإنجليزي: [[04 - Making decisions Policies in reinforcement learning]]

الفيديو القصير ده بيصيغ رسمياً إزاي algorithm الـ reinforcement learning بيختار actions. المصطلح الأساسي هو الـ **policy**.

## طرق كتير لاختيار الـ actions

في مثال مركبة المريخ فيه استراتيجيات ممكنة كتير. المركبة ممكن دايماً تتجه لأنهي reward أقرب. ممكن دايماً تروح للـ reward الأكبر، الـ $100$ على الشمال. ممكن دايماً تروح للـ reward الأصغر، وده مش باين حكيم بس لسه اختيار. أو ممكن تروح شمال عموماً، إلا لما تكون على بعد خطوة واحدة من الـ reward الأصغر، وساعتها تاخده — السلوك المخلوط من الفيديو اللي فات اللي ادى returns كويسة من كل state.

كل دول قواعد مختلفة لتقرير تعمل إيه في كل state. محتاجين اسم وترميز لقاعدة زي دي.

## الـ policy π

الـ **policy**، وبيتكتب بالحرف اليوناني باي $\pi$، هو function بياخد state $s$ كمدخل وبيطلع الـ action $a$ اللي يتاخد في الـ state دي:

$$a = \pi(s)$$

للاستراتيجية المخلوطة اللي فوق، الـ policy بيقول: في state 2 روح شمال، في state 3 روح شمال، في state 4 روح شمال، وفي state 5 روح يمين. يعني $\pi(2) = \text{left}$ و$\pi(3) = \text{left}$ و$\pi(4) = \text{left}$ و$\pi(5) = \text{right}$. تطبيق $\pi$ على أي state انت فيها بيقولك تعمل إيه هناك.

## هدف الـ reinforcement learning

بالترميز ده، هدف الـ reinforcement learning ممكن يتقال بدقة:

> نلاقي policy $\pi$ يقولك تاخد أنهي action في كل state، بحيث تعظّم الـ return.

دي المشكلة كلها. كل اللي باقي في الأسبوع — الـ value functions ومعادلة Bellman والـ algorithms — هو آلات عشان نلاقي الـ policy ده.

كلمة "policy" يمكن مش أكتر اسم وصفي؛ حاجة زي "controller" ممكن تبان طبيعية أكتر. بس policy هو المصطلح القياسي اللي كل اللي في الـ reinforcement learning بيستخدموه، فتستاهل تتعود عليه.

دلوقتي غطينا مفاهيم كتير: states وactions وrewards والـ discount factor والـ return والـ policies. الفيديو الجاي بيراجعهم مع بعض وبيوري إزاي نفس الصياغة بتوصف تطبيقات تانية، قبل ما نبدأ نبني algorithms نلاقي بيها policy كويس.

## جرّب بنفسك

1. اكتب الـ policy $\pi(s)$ لاستراتيجية "دايماً روح يمين"، لـ states 2 و3 و4 و5. باستخدام returns الفيديو اللي فات، هل ده policy كويس؟
2. بكلماتك، إيه هدف الـ reinforcement learning، متقال باستخدام كلمتي policy وreturn؟

## لينكات

- اللي قبله: [[03 - The Return in reinforcement learning - عربي]]
- اللي بعده: [[05 - Review of key concepts - عربي]]
