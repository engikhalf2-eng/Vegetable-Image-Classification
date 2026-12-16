# VegClassify — Streamlit UX/UI Interface

This package provides a redesigned Streamlit interface for the VegClassify vegetable image classification project through a separate `ui.py` file.

## Important Preservation Note

The existing project files are retained. The new interface imports and uses the existing `feature_extraction.py` and `model_loader.py` modules, along with the saved model artifacts.

The interface does not retrain, overwrite, or modify the saved KNN, SVM, or K-Means models. The original `app.py` file remains unchanged and available.

## Run the Redesigned Interface (Windows)

Open PowerShell in the project folder and execute:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run ui.py
```

To run the original interface, use:

```powershell
streamlit run app.py
```

## Application Pages

- **Dashboard:** Displays the project overview, number of test images, available algorithms, saved model performance, and model status.
- **Upload Image:** Allows users to upload an image from their device or select an image from the local dataset, preview it, choose an algorithm, and run classification.
- **Results:** Displays prediction results from KNN, SVM, and K-Means, including the mapped cluster label for K-Means.
- **Compare Algorithms:** Compares KNN and SVM classification results, displays K-Means clustering metrics, analyzes agreement and disagreement between algorithms, and provides per-class evaluation reports.
- **Settings:** Allows users to configure and validate the dataset path, inspect the feature extraction pipeline, and optionally run full test-set evaluation with downloadable CSV reports in a ZIP file.

## Dataset Structure

The configured dataset root is expected to contain the following folders:

```text
Vegetable Images/
├── test/
│   ├── Class_1/
│   ├── Class_2/
│   └── ...
└── validation/
    ├── Class_1/
    ├── Class_2/
    └── ...
```

Each class folder contains images belonging to that vegetable category.

The application uses the configured local dataset path. The default path in the code is:

```text
D:\project Pattern\dataset\archive (1)\Vegetable Images
```

## Feature Extraction Pipeline

The application uses a total of **1,860 extracted features** for each image:

| Feature Type | Number of Features |
|---|---:|
| HSV Color Histograms | 56 |
| Color Moments | 12 |
| HOG (Histogram of Oriented Gradients) | 1,764 |
| LBP (Local Binary Patterns) | 28 |
| **Total** | **1,860** |

The extracted feature vector is processed using the saved `StandardScaler` and PCA transformation before being passed to the saved models.

## Machine Learning Algorithms

The project uses three traditional machine learning algorithms:

### 1. K-Nearest Neighbors (KNN)
- A supervised classification algorithm.
- Uses the saved trained model.
- The number of neighbors is selected using validation data.
- Uses distance-weighted voting.

### 2. Support Vector Machine (SVM)
- A supervised classification algorithm.
- Uses an RBF kernel.
- Model parameters such as C and gamma are selected using validation data.

### 3. K-Means
- An unsupervised clustering algorithm.
- Uses 15 clusters corresponding to the 15 vegetable classes.
- Cluster labels are mapped to class names using the Hungarian assignment method.
- The mapped class name is displayed only as an associated cluster label, not as a supervised prediction.

## Model Evaluation and Comparison

The application provides evaluation and comparison tools for the three algorithms.

**For KNN and SVM:**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Classification report for each class

**For K-Means:**
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Silhouette Score

**Additional comparison features:**
- Agreement and disagreement analysis between KNN and SVM.
- Comparison of predictions for the same uploaded image.
- Per-class performance analysis.
- Processing error reports.

## Reports and Data Export

The application reads saved evaluation figures and reports from the `reports/` directory when displaying the initial evaluation snapshot.

Users can also run a full evaluation from the Settings page using the local test dataset.

The evaluation process generates or refreshes CSV reports, including:

- Summary metrics.
- Algorithm agreement analysis.
- K-Means clustering metrics.
- Per-class classification report.
- Prediction results.
- Processing errors.
- KNN confusion matrix.
- SVM confusion matrix.

All generated CSV reports can be downloaded together as a ZIP file.

## Important Notes

- The project uses traditional machine learning algorithms: KNN, SVM, and K-Means.
- No pretrained deep learning models are used in this implementation.
- The feature extraction pipeline uses HSV histograms, color moments, HOG, and LBP.
- GLCM is not part of the current feature extraction pipeline.
- KNN and SVM are supervised classifiers, while K-Means is an unsupervised clustering algorithm.
- The saved model artifacts are loaded without retraining or modifying them.
- Use the scikit-learn version pinned in `requirements.txt` (**1.7.2**) to maintain compatibility when loading the saved models.
