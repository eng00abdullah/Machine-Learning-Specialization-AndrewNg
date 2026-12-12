# Computation graph

الكورس: Advanced Learning Algorithms — الأسبوع 2: Neural Network Training
الفيديو 14 من 15 (8 دقايق، اختياري) — النسخة الإنجليزي: [[14 - Computation graph]]

## Computation graph: forward شمال ليمين، backprop يمين لشمال (اختياري)

**Computation graph** بيكسر حساب الـ cost لعقد صغيرة مربوطة بأسهم. مثال صغير: linear unit واحد $a = wx+b$، cost $J=\tfrac12(a-y)^2$، مثال واحد $x=-2$، $y=2$، parameters $w=2$، $b=8$.

Forward propagation (شمال ليمين):

$$c = wx = -4, \qquad a = c+b = 4, \qquad d = a-y = 2, \qquad J = \tfrac12 d^2 = 2$$

Backpropagation (يمين لشمال) بيسأل، عقدة عقدة، "لو الكمية دي زادت $\epsilon=0.001$، $J$ يزيد قد إيه؟"

- $\partial J/\partial d = 2$ (لأن $J=\tfrac12 d^2$، المشتقة $d=2$)
- $a$ يزيد $\epsilon$ ⇒ $d$ يزيد $\epsilon$ ⇒ $J$ يزيد $2\epsilon$، فـ $\partial J/\partial a = 2$
- بالمثل $\partial J/\partial c = 2$ و$\partial J/\partial b = 2$
- $w$ يزيد $\epsilon$ ⇒ $c=wx$ يتغير $x\epsilon=-2\epsilon$ ⇒ $J$ يتغير $2\cdot(-2\epsilon)=-4\epsilon$، فـ $\partial J/\partial w = -4$

كل خطوة بتضرب التأثير المحلي في المشتقة المحسوبة أصلاً في اتجاه التيار — دي قاعدة السلسلة، سواء استخدمت الاسم ولا لا. اتأكد: $w=2.001$ يدي $J=1.996002$، ناقص حوالي $4\epsilon$. صح.

الرسم اللي تحت بيوري الـ graph بقيم forward ومشتقات backprop.

![](../Charts/chart-computation-graph.png)

## ليه يمين لشمال كفء

المشتقات الوسيطة بتتعاد استخدامها: $\partial J/\partial a$ بيتحسب مرة ويتستخدم لـ $\partial J/\partial w$ و$\partial J/\partial b$ مع بعض. مع $n$ عقدة graph و$p$ parameter، backprop بيكلف حوالي $n+p$ خطوة بدل $n\times p$. لـ $n=10{,}000$ عقدة و$p=100{,}000$ parameter: $110{,}000$ خطوة بدل مليار. الكفاءة دي هي ليه backprop على computation graph هو إزاي TensorFlow/PyTorch بيحسبوا المشتقات.

## جرّب بنفسك

1. اتأكد إن $\partial J/\partial b = 2$ بزق $b$ لـ $8.001$.
2. ليه متقدرش تحسب $\partial J/\partial w$ الأول بكفاءة، شمال ليمين؟

## لينكات

- اللي قبله: [[13 - What is a derivative - عربي]]
- اللي بعده: [[15 - Larger neural network example - عربي]]
