# VegClassify — Vegetable Image Classification

A unified Streamlit interface for showcasing a vegetable image classification project using trained machine learning models stored in the `models/` directory.

## Project Components

- `app.py`: Main Streamlit application entry point.
- `ui.py`: Frontend interface and application pages, including the Dashboard, image upload, results, comparison, and settings.
- `feature_extraction.py`: Extracts image features using the same preprocessing pipeline used during model training.
- `model_loader.py`: Loads trained models and preprocessing artifacts and checks their compatibility.
- `models/`: Stores the trained KNN, SVM, and K-Means models, preprocessing pipeline, class names, and cluster mapping.
- `reports/`: Stores pre-existing CSV reports. The interface does not automatically modify these files.

## Features

1. Dashboard displaying a project summary and model status.
2. Upload an image from your device, with image preview and validity checks.
3. Select an image from a local dataset using the `dataset_root/test/<class_name>/` directory structure.
4. Run predictions using the saved KNN, SVM, and K-Means models.
5. Display individual model results and compare predictions for the same image.
6. Evaluate the test dataset when a valid dataset path is provided.
7. Display evaluation metrics, classification reports, and confusion matrices.
8. Download generated evaluation reports as a ZIP file.
9. Display clear error messages when required files are missing, an image is invalid, or an error occurs.

## Setup on Windows

Python 3.12 is recommended. It is also recommended to create a new virtual environment instead of copying an old `.venv` directory.

Open PowerShell in the project directory and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

After installing the required dependencies, start the application:

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## Dataset Setup

Place the vegetable dataset in any directory on your machine.

The selected dataset path must contain a `test` directory, with a separate subdirectory for each vegetable class.

Example:

```text
dataset/
  test/
    Bean/
    Bitter_Gourd/
    Bottle_Gourd/
    Brinjal/
    Broccoli/
    Cabbage/
    Capsicum/
    Carrot/
    Cauliflower/
    Cucumber/
    Papaya/
    Potato/
    Pumpkin/
    Radish/
    Tomato/
```

The example above illustrates the expected directory structure for the 15 classes.

From the Upload Image page:

1. Select `Choose from dataset`.
2. Enter the path to the dataset directory.
3. Select the desired class and image.

There is no need to copy the dataset into the project directory.

The same dataset path can be provided on the Results page to evaluate the test set.

## Feature Processing Pipeline

The feature extraction process uses the following components:

- Image preprocessing and resizing: `128 × 128`.
- HSV color histograms: `56` features.
- Color moments (HSV and Lab): `12` features.
- Histogram of Oriented Gradients (HOG): `1,764` features.
- Local Binary Patterns (LBP): `28` features.
- Total extracted features: `1,860`.

The extracted features are processed using a saved preprocessing pipeline consisting of:

1. StandardScaler for feature standardization.
2. PCA retaining 95% of the variance.

The same preprocessing pipeline is used during training and inference to maintain compatibility with the saved models.

## Machine Learning Models

The project uses three machine learning approaches:

### K-Nearest Neighbors (KNN)

A supervised classification algorithm that predicts the vegetable class based on the nearest training samples.

### Support Vector Machine (SVM)

A supervised classification algorithm that uses an RBF kernel to distinguish between vegetable classes.

### K-Means

An unsupervised clustering algorithm that groups images into clusters. A saved cluster-to-class mapping is used to display the corresponding vegetable class name.

K-Means is an unsupervised learning method; its displayed class name comes from the saved cluster mapping and should not be interpreted as a direct supervised prediction.

## Model Files

The `models/` directory contains the trained models and preprocessing artifacts required by the application.

Expected files include:

```text
models/
  knn_vegetable_model.pkl
  svm_final.joblib
  kmeans_final.joblib
  feature_scaler.pkl
  cluster_to_label.joblib
  class_names.npy
  model_info.json
```

The application requires the corresponding trained model and preprocessing files to be available before predictions can be performed.

The models are loaded from disk. The Streamlit interface does not retrain or modify the saved models.

## Important Notes

- The saved models are used as provided; running the interface does not retrain them.
- KNN and SVM are supervised classification algorithms, while K-Means is an unsupervised clustering algorithm.
- The SVM model does not provide reliable prediction probabilities in the current implementation. Therefore, the interface does not display an artificial confidence score.
- Test-set evaluation results depend on the actual images available in the selected dataset.
- Evaluation results are not fabricated when a dataset path is not provided.
- The `reports/` directory contains pre-existing CSV reports. The interface displays evaluation results and allows report downloads without automatically overwriting those files.
- The preprocessing pipeline must remain compatible with the saved models. Changing image size, feature extraction, or feature ordering requires retraining the models and updating the saved artifacts.
- The project pins `scikit-learn` to version `1.7.2` in `requirements.txt` to maintain a consistent environment with the expected model artifacts.

## Running the Project

The recommended execution order is:

1. Install Python 3.12.
2. Create and activate the virtual environment.
3. Install dependencies using `requirements.txt`.
4. Ensure all required trained model files are available in `models/`.
5. Start the application:

```powershell
streamlit run app.py
```

6. Open the application in your browser.
7. Upload an image or select one from the dataset.
8. Compare model predictions and evaluate the test set when a dataset path is available.

## Project Goal

The goal of VegClassify is to provide a unified and user-friendly interface for demonstrating vegetable image classification using traditional machine learning algorithms and comparing their behavior through image predictions and evaluation metrics.
