 # VegClassify — Start Here

## 1. Project Overview

VegClassify is a Vegetable Image Classification project using Traditional Machine Learning algorithms.

The project implements three algorithms:

- **KNN:** Supervised classification.
- **SVM:** Supervised classification.
- **K-Means:** Unsupervised clustering.

The system extracts handcrafted image features, trains the machine learning models, evaluates their performance, and provides an interactive Streamlit interface.

**Important:** The project uses traditional machine learning, not deep learning or pre-trained CNN models.

---

## 2. Project Requirements

- Python 3.12
- OpenCV
- NumPy
- Scikit-learn
- Pandas
- Joblib
- SciPy
- Streamlit
- Pillow
- Matplotlib
- Seaborn

Install the required packages using:

```bash
pip install -r requirements.txt
```

---

## 3. Dataset Structure

Download the Vegetable Image Dataset from Kaggle:

https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset

The dataset folder should contain:

```text
Vegetable Images/
│
├── train/
│   ├── Bean/
│   ├── Bitter_Gourd/
│   └── ...
│
├── validation/
│   ├── Bean/
│   ├── Bitter_Gourd/
│   └── ...
│
└── test/
    ├── Bean/
    ├── Bitter_Gourd/
    └── ...
```

**Important:** The project expects 15 vegetable classes. All 15 classes must be available when performing the final training.

---

## 4. Feature Extraction

The project uses handcrafted image features extracted through `feature_extraction.py`.

The feature vector contains:

| Feature | Number of Features |
|---|---:|
| HSV Histograms | 56 |
| Color Moments | 12 |
| HOG | 1,764 |
| LBP | 28 |
| **Total** | **1,860** |

After feature extraction, the training pipeline applies:

- StandardScaler
- PCA (95% variance)

The same feature extraction and preprocessing pipeline is used during training and prediction.

**Note:** The current implementation uses LBP for texture features; it does not currently implement GLCM.

---

## 5. Initial Quick Training (Testing Only)

Before running the full training, you can perform a quick sanity test.

Open the terminal inside the project folder and run:

```bash
python train_fixed.py --data "D:\YourPath\Vegetable Images" --limit 1500 --aug 1 --out models
```

Replace the dataset path with your actual dataset location.

This is only a quick test to check that the training pipeline runs.

**Important:**
- Check that all 15 classes are included in the output.
- If any class is missing, do not use these generated models.
- Quick training is not the final training.
- The final full training must be performed afterward.

---

## 6. External Real-World Images

To evaluate how well the models generalize to images outside the original dataset, prepare an external test folder.

Recommended structure:

```text
external_test/
│
├── Bean/
├── Bitter_Gourd/
├── Bottle_Gourd/
├── Brinjal/
├── Broccoli/
└── ...
```

Use approximately 10–20 real-world images per class.

Images can be collected from:
- Mobile phone cameras.
- Google Images.
- Other independent real-world sources.

Try to use different backgrounds, lighting conditions, angles, distances, and image qualities.

**Important:** External images should not be used during training. They are reserved for independent evaluation.

---

## 7. Final Full Training

After preparing the dataset and external images, run the final training command:

```bash
python train_fixed.py --data "D:\YourPath\Vegetable Images" --external external_test --aug 2 --out models
```

The training process includes:

1. Loading the dataset.
2. Extracting image features.
3. Detecting near-duplicate images.
4. Creating duplicate-aware training, validation, and test splits.
5. Applying data augmentation to training images only.
6. Applying StandardScaler and PCA.
7. Selecting KNN and SVM configurations using validation data.
8. Training K-Means and mapping clusters to class labels.
9. Evaluating the models on the clean test split.
10. Evaluating KNN and SVM on external images when provided.

The training process also reports the training-validation performance gap to help identify possible overfitting.

---

## 8. Generated Model Files

After successful full training, the `models/` folder should contain:

```text
models/
│
├── knn_vegetable_model.pkl
├── svm_final.joblib
├── kmeans_final.joblib
├── feature_scaler.pkl
├── cluster_to_label.joblib
├── class_names.npy
└── model_info.json
```

These files are loaded by `model_loader.py`.

Do not remove or rename these files because the application depends on them.

---

## 9. Backend Verification

After full training, run:

```bash
python backend_check.py
```

This script checks:

- Feature extraction output shape.
- Feature data type.
- Model loading.
- KNN prediction.
- SVM prediction.
- K-Means prediction.

**Important:** This is a backend smoke test. It confirms that the models can load and produce predictions, but it does not measure classification accuracy or prove that overfitting has been solved.

---

## 10. Run the Streamlit Application

After successful training and backend verification, run:

```bash
streamlit run app.py
```

The application provides:

- Dashboard.
- Image Upload.
- Classification Results.
- Algorithm Comparison.
- Model Information.
- Evaluation Metrics.
- Confusion Matrices.
- Per-class Classification Reports.
- K-Means Clustering Metrics.
- Downloadable ZIP evaluation report.

The application uses the saved model files inside the `models/` folder.

**Note:** Evaluation results are displayed in the application and can be downloaded as a ZIP file. The application does not automatically save CSV files inside the `reports/` folder.

---

## 11. Important Notes

1. Always run full training before using the final application.
2. Make sure all 15 vegetable classes are present.
3. Do not use external images during training.
4. Keep the generated model files inside the `models/` folder.
5. Use the same feature extraction pipeline for training and prediction.
6. KNN and SVM are supervised classification algorithms.
7. K-Means is an unsupervised clustering algorithm.
8. External test accuracy is an important indicator of real-world generalization.
9. A successful backend check does not guarantee high accuracy.

---

## 12. Recommended Execution Order

Follow this order when running the project for the first time:

```text
1. Install Requirements
        ↓
2. Prepare Dataset
        ↓
3. Run Quick Training (Optional)
        ↓
4. Prepare External Images
        ↓
5. Run Full Training
        ↓
6. Run Backend Check
        ↓
7. Run Streamlit Application
```

**Project Name:** VegClassify

**Algorithms:** KNN, SVM, K-Means

**Framework:** Python + Streamlit

**Feature Extraction:** HSV Histograms, Color Moments, HOG, LBP

**Number of Classes:** 15
