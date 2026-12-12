# Larger neural network example

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 15 من 15 (9 دقايق، اختياري) — النسخة الإنجليزي: [[15 - Larger neural network example]]

## Backprop على network طبقتين (اختياري)

نفس الفكرة، network أكبر شوية: hidden unit واحد، output unit واحد، ReLU activations، مثال واحد $x=1$، $y=5$، parameters $w_1=2$، $b_1=0$، $w_2=3$، $b_2=1$.

Forward propagation:

$$a_1 = g(w_1 x + b_1) = g(2) = 2, \qquad a_2 = g(w_2 a_1 + b_2) = g(7) = 7, \qquad J = \tfrac12(a_2-y)^2 = \tfrac12(2)^2 = 2$$

كـ computation graph: $t_1=w_1x$، $z_1=t_1+b_1$، $a_1=g(z_1)$، $t_2=w_2a_1$، $z_2=t_2+b_2$، $a_2=g(z_2)$، $J=\tfrac12(a_2-y)^2$. الـ $z$ الاتنين موجبين، فـ ReLU بيتصرف كـ identity هنا.

Backprop يمين لشمال يدي $\partial J/\partial a_2 = 2$، $\partial J/\partial z_2 = 2$، $\partial J/\partial b_2 = 2$، $\partial J/\partial t_2 = 2$، ومكمل لورا، $\partial J/\partial w_1 = 6$. اتأكد من الأخير: $w_1=2.001 \Rightarrow a_1=2.001 \Rightarrow a_2=3(2.001)+1=7.003 \Rightarrow J=\tfrac12(2.003)^2=2.006005$، زاد حوالي $6\epsilon$. صح.

البديل — زق كل parameter لوحده وإعادة forward propagation — بيكلف $n\times p$ خطوة. Backprop بيجيب كل المشتقات في حوالي $n+p$. الـ frameworks بتأتمت ده بـ **autodiff** (automatic differentiation) على الـ computation graph، وعشان كده مبقتش تشتق معادلات backprop بإيدك زي ما الباحثين كانوا بيعملوا قبل TensorFlow/PyTorch. مستوى التفاضل اللازم لاستخدام neural networks بقى أقل من زمان.

## جرّب بنفسك

1. احسب $\partial J/\partial w_2$ بطريقة الزقة ($\epsilon=0.001$).
2. إيه هو autodiff، في جملة واحدة؟

## لينكات

- اللي قبله: [[14 - Computation graph - عربي]]
