# Inference in Code

الكورس: Advanced Learning Algorithms — الأسبوع 1: Neural Networks
الفيديو 8 من 17 (8 دقايق) — النسخة الإنجليزي: [[08 - Inference in Code]]

## TensorFlow ومثال القهوة

**TensorFlow** من أهم frameworks الـ deep learning (التاني المشهور PyTorch؛ التخصص ده بيستخدم TensorFlow). المثال بيتحول لتحميص القهوة: بتتحكم في **درجة حرارة** التحميص و**مدته**، والـ label هو القهوة طعمها حلو ($y = 1$) ولا وحش ($y = 0$).

الحدس: حرارة قليلة أو مدة قصيرة ← مش مستوية؛ مدة طويلة أو حرارة عالية ← محروقة. بس الإعدادات جوه منطقة مثلث صغيرة بتدي قهوة حلوة. (مبسط، بس فيه مشاريع ML جدية على تحميص القهوة.)

الرسم ده بيبين مثلث القهوة الحلوة والإعداد المثال، 200 درجة لمدة 17 دقيقة.

![](../Charts/chart-coffee.png)

## كود الـ inference، layer بـ layer

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

x = np.array([[200.0, 17.0]])          # temperature, duration
layer_1 = Dense(units=3, activation="sigmoid")
a1 = layer_1(x)                        # 3 numbers, e.g. [0.2, 0.7, 0.3]
layer_2 = Dense(units=1, activation="sigmoid")
a2 = layer_2(a1)                       # 1 number, e.g. 0.8
yhat = 1 if a2 >= 0.5 else 0
```

النقط الأساسية:

- **`Dense`** اسم نوع الـ layer اللي اتعلمته لحد دلوقتي: كل unit متوصل بكل مدخل من الـ layer اللي قبلها. (أنواع layers تانية جاية بعدين.)
- كائن الـ layer عبارة عن **function**: ‏`layer_1(x)` بيطبق الـ layer على المدخل ويرجع الـ activations. ‏`units=3` معناها تلاتة hidden units؛ و`activation="sigmoid"` هي الـ activation function ‏$g$.
- `a1` فيها تلات أرقام لأن layer 1 فيها تلات units؛ و`a2` رقم واحد. اعمل threshold عند 0.5 لو عاوز تنبؤ ثنائي.
- تفاصيل زي استيراد TensorFlow وتحميل الـ parameters ‏$W, b$ متغطية في الـ lab.

## نفس النمط للأرقام

Network الأرقام من الفيديو اللي فات نفس البنية بالظبط، بس layers أكبر:

```python
x = np.array([[ ... 64 pixel values ... ]])
layer_1 = Dense(units=25, activation="sigmoid")
a1 = layer_1(x)
layer_2 = Dense(units=15, activation="sigmoid")
a2 = layer_2(a1)
layer_3 = Dense(units=1, activation="sigmoid")
a3 = layer_3(a2)
yhat = 1 if a3 >= 0.5 else 0
```

حاجة لازم تتظبط هي بنية NumPy arrays اللي بتغذيها — لاحظ الأقواس المربعة المضاعفة في `x`. ده الفيديو الجاي.

## جرّب بنفسك

1. في كود القهوة، ليه `a1` فيها تلات أرقام و`a2` رقم واحد بس؟
2. `Dense` معناها إيه، و`layer_1` في الكود عبارة عن إيه — data ولا function؟

## لينكات

- اللي قبله: [[07 - Inference making predictions (forward propagation) - عربي]]
- اللي بعده: [[09 - Data in TensorFlow - عربي]]
