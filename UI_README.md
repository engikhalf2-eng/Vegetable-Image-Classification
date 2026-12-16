# VegClassify — New UX/UI layer

This package adds a separate Streamlit interface in `ui.py`.

## Important preservation note

The existing project files are retained as supplied. In particular, this UI imports and uses the existing `feature_extraction.py` and `model_loader.py` functions and the saved model artifacts. It does not retrain, overwrite, or modify the KNN, SVM, or K-Means models. The original `app.py` is retained unchanged and remains available.

## Run the redesigned interface (Windows)

Open PowerShell in this project folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run ui.py
```

To run the original interface instead, use `streamlit run app.py`.

## Pages

- Dashboard: project overview, saved model metrics, quick actions and model status.
- Upload Image: upload from the device or choose an image from the local dataset, preview it, select an algorithm and run inference.
- Results: prediction outputs and saved evaluation snapshot.
- Compare Algorithms: KNN/SVM classification metrics, K-Means clustering metrics, agreement analysis and per-class report.
- Settings: dataset path validation, feature pipeline details and optional full test-set evaluation with downloadable CSV report ZIP.

## Dataset layout

The configured dataset root should contain `test/` and optionally `validation/`, each with one folder per vegetable class.

## Notes

- The interface uses the saved scaler and the 1,860-feature extraction pipeline (HSV histograms 56 + colour moments 12 + HOG 1,764 + LBP 28), then scaler + PCA.
- KNN and SVM are supervised classifiers. K-Means is unsupervised; its mapped class name is shown only as an associated cluster label.
- The saved evaluation figures shown initially are read from `reports/`. Running evaluation from Settings recalculates the metrics from the local test dataset and refreshes those CSV reports.
- Use the scikit-learn version pinned in `requirements.txt` (1.7.2) when loading the saved models.
