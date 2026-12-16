# VegClassify — Vegetable Image Classification

A unified Streamlit interface for showcasing a vegetable image classification project using the trained models available in `models/`.

## Project Components

- `app.py`: Streamlit entry point.
- `ui.py`: Frontend interface and pages for Dashboard, image upload, results, comparison, and settings.
- `feature_extraction.py`: Feature extraction using the same processing pipeline adopted in the project.
- `model_loader.py`: Loading models and preprocessing artifacts and verifying their compatibility.
- `models/`: Files for KNN, SVM, K-Means, Scaler, class names, and cluster mapping.
- `reports/`: Pre-existing CSV reports. They are not modified by the interface.

## Features

1. Dashboard showing project summary and model status.
2. Upload an image from the device with preview and image validity checks.
3. Select an image from a local Dataset folder, from `dataset_root/test/<class_name>/`.
4. Run KNN, SVM, and K-Means using the current trained files.
5. Display each model's results and compare their predictions on the same image.
6. Evaluate the test set when a Dataset path is provided, with performance reports and confusion matrices.
7. Download evaluation reports as a ZIP file.
8. Clear messages when files are missing, an image is invalid, or an error occurs.

## Setup on Windows

It is recommended to use Python 3.12 and a new virtual environment. Do not copy an old `.venv` folder into the new runtime environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local link that appears in the terminal.

## Dataset Setup

Place the dataset in any folder on your machine. The selected path must contain a `test` folder, and inside it a folder for each class, for example:

```text
dataset/
  test/
    Bean/
    Bitter_Gourd/
    Bottle_Gourd/
    ...
```

From the Upload Image page, choose `Choose from dataset`, enter the dataset folder path, then select the desired image. There is no need to copy the dataset into the project.

From the Results page you can enter the same path to run test-set evaluation.

## Feature Processing Pipeline

- Resize: `64 × 64`
- RGB Histogram: `96` values
- HOG: `1,764` values
- LBP: `10` values
- Total features: `1,860` (then StandardScaler + PCA)
- StandardScaler is applied before prediction.

## Important Notes

- The saved models were not trained or modified.
- KNN and SVM are supervised classification, while K-Means is unsupervised clustering. The name shown for K-Means is the saved cluster mapping and is not a supervised classification.
- The current SVM file does not provide reliable prediction probabilities; therefore the interface does not display an artificial confidence score.
- Test-set evaluation numbers depend on the actual images present in the Dataset, and results are not fabricated when it is not provided.
- The model files were saved with scikit-learn version `1.7.2`; therefore the same version is pinned in `requirements.txt` to reduce compatibility risks.
