# XGBoost

الكورس: Advanced Learning Algorithms — الأسبوع 4: Decision Trees
الفيديو 12 من 14 (13 دقيقة) — النسخة الإنجليزي: [[12 - XGBoost]]

## الـ boosting: ركز على اللي بتغلط فيه

**XGBoost** (اختصار eXtreme Gradient Boosting) هي دلوقتي التطبيق الأكثر استخداماً للـ decision tree ensembles: سريعة، open source، وبتكسب مسابقات machine learning زي Kaggle كتير، جنب الـ deep learning.

هي بتعدل إجراء الـ bagging. في الـ bagging، كل training set معاد سحبها بتختار الأمثلة باحتمال متساوي $1/m$. في **الـ boosting**، بعد أول شجرة، الأمثلة اللي الأشجار لحد دلوقتي بتصنفها غلط بتبقى مرجحة أكتر للاختيار. كل شجرة جديدة بتركز انتباهها على الأمثلة اللي الـ ensemble لسه بيغلط فيها.

التشبيه هو التدريب المتعمد (deliberate practice): تعلم مقطوعة بيانو بيبقى أسرع لو اتدربت على الأجزاء اللي بتعزفها وحش، بدل ما تعيد المقطوعة الخمس دقايق كلها. الرسم اللي تحت بيوري حلقة الـ boosting.

![](../Charts/chart-boosting.png)

## بتشتغل إزاي

1. درّب شجرة 1 على مجموعة معاد سحبها، زي الـ bagging.
2. شغلها على الـ training set الأصلية وعلّم على الأمثلة اللي جابتها صح واللي غلطت فيها.
3. لشجرة 2، اسحب باحتمال أعلى للأمثلة المصنفة غلط.
4. كرر $B$ مرة: وانت بتبني شجرة $b$، زود وزن الأمثلة اللي الأشجار من $1$ لـ $b-1$ لسه بتغلط فيها.

رياضيات تزود الاحتمال قد إيه بالظبط معقدة، بس مش محتاجها عشان تستخدم المكتبة. ملحوظتين عن التطبيق: XGBoost فعلياً بتدي **أوزان** مختلفة للأمثلة بدل السحب الحرفي، وده أكفأ، وعندها **regularization** مدمجة لمنع الـ overfitting وقيم افتراضية كويسة لمعايير التقسيم والإيقاف.

## استخدامها

```python
from xgboost import XGBClassifier

model = XGBClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

للـ regression، بدّلها بـ `XGBRegressor` والباقي زي ما هو.

## جرّب بنفسك

1. إيه الفرق الأساسي بين الـ bagging والـ boosting في إزاي بيانات تدريب كل شجرة جديدة بتتختار؟
2. ليه XGBoost بتستخدم أوزان للأمثلة بدل السحب with replacement حرفياً؟

## لينكات

- اللي قبله: [[11 - Random forest algorithm - عربي]]
- اللي بعده: [[13 - When to use decision trees - عربي]]
