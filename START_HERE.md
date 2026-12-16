# خطوات التشغيل (بالترتيب)

1. Python 3.12 + بيئة جديدة (ماتستخدمش .venv القديم):
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt

2. جرّب تدريب سريع (دقايق) للتأكد إن كله شغال:
   python train_fixed.py --data "المسار\Vegetable Images" --limit 1500 --aug 1 --out models

3. التدريب الكامل (يستغرق وقت طويل). جهّز external_test\<ClassName>\ بـ 10-20 صورة حقيقية لكل خضار:
   python train_fixed.py --data "المسار\Vegetable Images" --external external_test --aug 2

4. اختبار:
   python backend_check.py
5. تشغيل:
   streamlit run app.py

ملاحظات:
- reports\*.csv قديمة؛ أعد توليدها من صفحة Results بعد التدريب.
