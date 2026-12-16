# خطوات التشغيل
1. انسخ الملفات الثلاثة (feature_extraction.py, model_loader.py, train_fixed.py) فوق ملفات مشروع Vegetable-ML-Integrated (استبدل القديم).
2. pip install scipy   (باقي المكتبات موجودة)
3. python train_fixed.py --data "D:/.../Vegetable Images" --external external_test --aug 2
   (external_test/<ClassName>/ فيه 10-20 صورة حقيقية من الموبايل/جوجل لكل خضار — دي المقياس الحقيقي)
4. streamlit run app.py   (الموديلات الجديدة بتتحفظ في models/ بنفس الأسماء)
5. عدّل النصوص "1,870 features" في app.py (سطر 46, 118, 1119) و ui.py (508-510).
