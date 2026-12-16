# Run Steps (in order)

1. Python 3.12 + new environment (do not use the old .venv):
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt

2. Try a quick training run (a few minutes) to confirm everything works:
   python train_fixed.py --data "path\Vegetable Images" --limit 1500 --aug 1 --out models

3. Full training (takes a long time). Prepare external_test\<ClassName>\ with 10–20 real images per vegetable:
   python train_fixed.py --data "path\Vegetable Images" --external external_test --aug 2

4. Test:
   python backend_check.py
5. Run:
   streamlit run app.py

Notes:
- reports\*.csv are old; regenerate them from the Results page after training.
