  # Feature Extraction and Model Training

## 1. Feature Extraction

The project uses a shared feature extraction pipeline implemented in `feature_extraction.py`. This module is used by both the training script and the Streamlit application to ensure consistency between training and inference.

The pipeline extracts color, shape, and texture information from vegetable images.

### 1.1 Image Decoding

Images are decoded using OpenCV's `cv2.imdecode()` function.

- Image data is read from bytes.
- Images are decoded in BGR color format.
- The alpha channel is not retained when decoding images.
- If an image cannot be decoded, a `ValueError` is raised.

### 1.2 Image Preprocessing

Before feature extraction, each image passes through the following steps:

1. **Input Validation:** Checks that the image is not empty.
2. **Channel Handling:** Converts grayscale images to three-channel BGR and removes the alpha channel from four-channel images.
3. **Center Cropping:** Crops the image into a square using its center to avoid distorting non-square images.
4. **Image Resizing:** Resizes the cropped image to `128 × 128` pixels using OpenCV's `INTER_AREA` interpolation.
5. **Gray-World White Balancing:** Adjusts the average channel intensities to reduce color casts caused by different lighting conditions.

### 1.3 Feature Extraction Techniques

The system extracts four groups of features.

#### A. HSV Color Histograms

HSV color space is used to represent color information through three channels:

- Hue: 24 histogram bins.
- Saturation: 16 histogram bins.
- Value: 16 histogram bins.

Each histogram is normalized by its total sum.

**Total: 56 features.**

#### B. Color Moments

Color moments describe the statistical distribution of image colors.

The system converts the image into:

- HSV color space.
- Lab color space.

For each of the three channels in both color spaces, it calculates:

- Mean.
- Standard deviation.

This produces:

**Total: 12 features.**

#### C. Histogram of Oriented Gradients (HOG)

HOG is used to capture shape and edge information.

The grayscale image is enhanced using CLAHE (Contrast Limited Adaptive Histogram Equalization) before HOG extraction.

HOG parameters:

- Image size: `128 × 128`.
- Orientations: 9.
- Pixels per cell: `16 × 16`.
- Cells per block: `2 × 2`.
- Block normalization: `L2-Hys`.

**Total: 1,764 features.**

#### D. Local Binary Patterns (LBP)

LBP is used to capture texture information at two different scales.

**First scale:**
- Number of neighbors: 8.
- Radius: 1.
- Method: Uniform.
- Histogram bins: 10.

**Second scale:**
- Number of neighbors: 16.
- Radius: 2.
- Method: Uniform.
- Histogram bins: 18.

Both histograms are normalized using density-based histogram calculation.

**Total: 28 features.**

### 1.4 Total Feature Vector

The extracted feature groups are concatenated into one feature vector.

| Feature Extraction Method | Number of Features |
|---|---:|
| HSV Color Histograms | 56 |
| Color Moments | 12 |
| HOG | 1,764 |
| LBP | 28 |
| **Total** | **1,860** |

The extracted feature vector is converted to `float32`.

The function `extract_features_bgr()` returns a two-dimensional NumPy array with the shape:

`(1, 1860)`

The expected feature count is calculated dynamically using `EXPECTED_FEATURES` in `feature_extraction.py`.

---

## 2. Data Loading and Preparation

Model training is implemented in `train_fixed.py`.

The training script loads images from the following directories:

```text
Vegetable Images/
    train/
    validation/
    test/
```

Each directory contains separate subfolders representing the vegetable classes.

Supported image formats:

- JPG
- JPEG
- PNG
- BMP
- WEBP

Images are loaded using OpenCV's `cv2.imdecode()` with NumPy's `fromfile()` to support file paths containing non-ASCII characters.

The class names are collected from the available class folders and sorted alphabetically. Each class is assigned a numerical label.

---

## 3. Near-Duplicate Detection and Data Leakage Prevention

One of the important steps in the training pipeline is detecting near-duplicate images.

The project uses Difference Hash (dHash) to identify visually similar images.

### 3.1 Difference Hash (dHash)

- Images are converted to grayscale.
- Each image is resized to `17 × 16` pixels.
- Horizontal pixel differences are calculated to generate a binary hash.
- The same process is applied to the horizontally flipped image.
- The smaller hash representation is selected to make the hash flip-invariant.

### 3.2 Duplicate Grouping

The `group_duplicates()` function groups similar images using Hamming distance.

- The hash is divided into eight chunks.
- Images sharing a chunk are considered candidates for comparison.
- Images with a Hamming distance of 10 or less are grouped together.

This helps prevent near-duplicate images from appearing in different data splits.

The script also reports:

- Number of detected near-duplicate images.
- Number of duplicate groups spanning more than one original dataset split.

---

## 4. Train, Validation, and Test Splitting

After feature extraction and duplicate grouping, the script creates new data splits using:

`StratifiedGroupKFold`

Configuration:

- Number of splits: 6.
- Shuffling: Enabled.
- Random state: 42.

The generated folds are assigned as follows:

| Dataset Split | Selected Folds |
|---|---|
| Training | Folds 2, 3, 4, and 5 |
| Validation | Fold 1 |
| Testing | Fold 0 |

This approach maintains class stratification while keeping images from the same duplicate group within a single split.

**Important:** The original `train`, `validation`, and `test` labels are used to load the images, but the script creates new splits from the combined dataset. The original split assignments are not preserved.

---

## 5. Data Augmentation

Data augmentation is applied to training images only.

The number of augmented copies per original training image is controlled by the `--aug` argument. Its default value is 2.

The augmentation techniques include:

1. Random horizontal flipping.
2. Random rotation between -25 and +25 degrees.
3. Random scaling between 1.0 and 1.4.
4. Random brightness and contrast adjustments.
5. Random color channel variations.
6. Gaussian blur.
7. Random Gaussian noise.

The augmented images are processed through the same preprocessing and feature extraction functions as the original images.

Validation and test images are not augmented.

---

## 6. Feature Scaling and Dimensionality Reduction

Before model training, the extracted features are standardized and reduced using a preprocessing pipeline.

The pipeline consists of:

### 6.1 StandardScaler

`StandardScaler` standardizes the extracted features by removing the mean and scaling to unit variance.

### 6.2 Principal Component Analysis (PCA)

PCA reduces the dimensionality of the feature vectors while retaining 95% of the variance.

Configuration:

- `n_components=0.95`
- `random_state=42`

The preprocessing pipeline is implemented using:

`Pipeline([("scaler", StandardScaler()), ("pca", PCA(...))])`

The pipeline is fitted using training data only.

Validation and test data are transformed using the already-fitted pipeline to avoid data leakage.

The resulting PCA feature dimensions are used as the input for all three machine learning models.

---

## 7. Model Training and Hyperparameter Selection

The project trains three machine learning models: KNN, SVM, and K-Means.

### 7.1 K-Nearest Neighbors (KNN)

KNN is a supervised machine learning algorithm that classifies a sample based on the nearest training samples.

Configuration search:

| Parameter | Values |
|---|---|
| Number of neighbors (K) | 5, 7, 9, 15, 21 |
| Weights | `distance` |
| Number of jobs | -1 |

Each candidate model is trained using the training data and evaluated using the validation data.

The model with the highest validation accuracy is selected.

K=1 is intentionally excluded from the search because it can memorize individual training samples and contribute to overfitting.

### 7.2 Support Vector Machine (SVM)

SVM is a supervised classification algorithm used to separate vegetable classes.

Configuration:

- Kernel: RBF.
- Class weighting: `balanced`.

The training script searches the following values:

| Parameter | Candidate Values |
|---|---|
| C | 1, 3, 10, 30 |
| Gamma | `scale`, `0.3 / PCA dimensions`, `3 / PCA dimensions` |

Each combination is evaluated using validation accuracy.

The best-performing configuration is selected for final test evaluation.

### 7.3 K-Means Clustering

K-Means is an unsupervised clustering algorithm.

Configuration:

- Number of clusters: Equal to the number of vegetable classes.
- `n_init=20`.
- `random_state=42`.

The model is fitted using the transformed training features.

#### Cluster-to-Class Mapping

Since K-Means produces cluster IDs rather than class labels, the project uses the Hungarian algorithm to create a cluster-to-class mapping.

The mapping is generated by comparing the training cluster assignments with their known class labels.

This allows the application to display a vegetable class name for each predicted cluster.

However, K-Means remains an unsupervised clustering algorithm and is not equivalent to supervised classification.

---

## 8. Overfitting and Underfitting Evaluation

The training script checks the performance gap between training and validation data for KNN and SVM.

To reduce computation time, a random subset of up to 6,000 training samples is used for the training score calculation.

The script calculates:

`Gap = Training Accuracy - Validation Accuracy`

The reported status is determined as follows:

| Condition | Status |
|---|---|
| Gap greater than 0.08 | OVERFITTING |
| Validation accuracy below 0.70, when the previous condition is false | UNDERFITTING |
| Otherwise | OK |

These labels are diagnostic indicators based on the implemented thresholds. They do not independently prove that a model has or has not overfitted.

---

## 9. Model Evaluation

After hyperparameter selection, the selected KNN and SVM models are evaluated on the clean test split.

### 9.1 KNN and SVM

The script reports:

- Test accuracy.
- SVM classification report.
- Precision.
- Recall.
- F1-score.
- Support for each class.

The test split is not used for hyperparameter selection.

### 9.2 K-Means

K-Means is evaluated using:

- Adjusted Rand Index (ARI).
- Normalized Mutual Information (NMI).
- Mapped accuracy using the saved cluster-to-class mapping.

These metrics provide different views of clustering performance.

Mapped accuracy depends on the cluster mapping generated from the training data.

---

## 10. External Real-World Evaluation

The training script optionally supports an external dataset containing real-world vegetable images.

Expected structure:

```text
external_test/
    Bean/
        image1.jpg
        image2.jpg
    Bitter_Gourd/
        image1.jpg
        image2.jpg
    Bottle_Gourd/
        image1.jpg
        image2.jpg
    ...
```

Recommended collection: approximately 10–20 images per class when possible.

External images are:

- Loaded from their corresponding class folders.
- Processed using `extract_features_bgr()`.
- Transformed using the preprocessing pipeline fitted on training data.
- Evaluated using the selected KNN and SVM models.

External images are not used for training, augmentation, or hyperparameter selection.

External evaluation is optional. When valid external images are found, the script prints KNN and SVM accuracy on this dataset.

This evaluation provides an additional measure of real-world generalization, although its reliability depends on the diversity and quality of the external images.

---

## 11. Saving the Trained Models

After training and evaluation, the script saves all required artifacts to the output directory.

The default output directory is `models/`.

| Saved File | Purpose |
|---|---|
| `knn_vegetable_model.pkl` | Trained KNN classifier |
| `svm_final.joblib` | Trained SVM classifier |
| `kmeans_final.joblib` | Trained K-Means model |
| `feature_scaler.pkl` | Fitted StandardScaler and PCA pipeline |
| `cluster_to_label.joblib` | K-Means cluster-to-class mapping |
| `class_names.npy` | Ordered vegetable class names |

The preprocessing pipeline is saved under the filename `feature_scaler.pkl` for compatibility with the existing application.

---

## 12. Model Loading and Compatibility Validation

The `model_loader.py` module loads the saved models and preprocessing artifacts.

It performs several validation checks before returning the artifacts.

### 12.1 Required File Validation

The loader searches for the required files in:

1. The `models/` directory.
2. The project root directory.

If a required file is missing, a `FileNotFoundError` is raised.

### 12.2 Feature Dimension Validation

The loader verifies that:

- The preprocessing pipeline expects `EXPECTED_FEATURES` raw features.
- The PCA output dimensions match the input dimensions expected by KNN, SVM, and K-Means.

### 12.3 Class Validation

The loader checks that:

- Exactly 15 class names are available.
- All class names are unique.
- KNN and SVM class IDs match the order in `class_names.npy`.

### 12.4 K-Means Mapping Validation

The loader verifies that:

- Every cluster ID has a corresponding mapping.
- No invalid cluster IDs are included.
- All mapped class names exist in `class_names.npy`.

If any validation fails, the loader raises a descriptive error instead of silently loading incompatible artifacts.

---

## 13. Training Instructions

### Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If SciPy is not already included:

```powershell
pip install scipy
```

### Full Training with External Evaluation

```powershell
python train_fixed.py --data "D:/YourPath/Vegetable Images" --external external_test --aug 2
```

### Full Training Without External Evaluation

```powershell
python train_fixed.py --data "D:/YourPath/Vegetable Images" --aug 2
```

### Optional Training Arguments

| Argument | Description | Default |
|---|---|---|
| `--data` | Main dataset directory | Required |
| `--external` | External evaluation directory | None |
| `--aug` | Augmented copies per training image | 2 |
| `--out` | Model output directory | `models` |
| `--limit` | Maximum number of images to process | 0 (all images) |

**Note:** `--limit` is intended for quick testing only. It may result in missing classes. Use the full dataset for final training, especially because the current model loader requires exactly 15 classes.

---

## 14. Complete Training Workflow

The overall process can be summarized as follows:

1. Load images from the original dataset directories.
2. Decode and preprocess the images.
3. Extract 1,860 features per image.
4. Detect and group near-duplicate images.
5. Create new grouped training, validation, and test splits.
6. Apply augmentation to training images only.
7. Fit StandardScaler and PCA on training features.
8. Train and select the best KNN configuration.
9. Train and select the best SVM configuration.
10. Train K-Means and calculate its cluster mapping.
11. Check overfitting and underfitting indicators for KNN and SVM.
12. Evaluate the selected models on the clean test split.
13. Optionally evaluate KNN and SVM on external real-world images.
14. Save the trained models and preprocessing artifacts.
15. Load and validate the saved artifacts using `model_loader.py`.

**Important:** The training and inference processes must use the same `feature_extraction.py` implementation and the same saved preprocessing pipeline. If the feature extraction logic changes, the models must be retrained to maintain compatibility.
