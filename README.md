 # VegClassify — Vegetable Image Classification

A unified Streamlit interface for showcasing a vegetable image classification project using the trained models available in the `models/` directory.

## Project Components

- `app.py`: Streamlit application entry point.
- `ui.py`: Frontend interface containing the project pages, including Dashboard, Image Upload, Results, Comparison, and Settings.
- `feature_extraction.py`: Image preprocessing and feature extraction using the project's training pipeline.
- `model_loader.py`: Loads the trained models and preprocessing artifacts and checks their compatibility.
- `models/`: Contains the trained KNN, SVM, and K-Means models, feature preprocessing pipeline, class names, and cluster mapping.
- `reports/`: Contains pre-existing CSV reports. These files are not automatically modified by the interface.

## Features

1. **Dashboard:** Displays a summary of the project and the status of the required model files.
2. **Image Upload:** Allows users to upload an image from their device, preview it, and check its validity.
3. **Dataset Image Selection:** Allows users to select an image from a local dataset using the `dataset_root/test/<class_name>/` folder structure.
4. **Model Prediction:** Runs the available KNN, SVM, and K-Means models using the saved trained files.
5. **Model Comparison:** Displays and compares the predictions made by the three models for the same image.
6. **Test Set Evaluation:** Evaluates the models on the test dataset when a valid dataset path is provided.
7. **Performance Reports:** Displays evaluation metrics, classification reports, and confusion matrices.
8. **Report Export:** Allows users to download the generated evaluation reports as a ZIP file.
9. **Error Handling:** Displays clear messages when model files are missing, an image is invalid, or an error occurs.

## Setup on Windows

Python 3.12 is recommended. It is also recommended to create a new virtual environment rather than copying an existing `.venv` folder from another machine.

### 1. Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
```

### 2. Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the Application

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## Dataset Setup

Place the vegetable dataset in any folder on your computer.

The dataset path selected in the application must contain a `test` directory with a separate folder for each vegetable class.

Example:

```text
dataset/
  train/
  validation/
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

The dataset does not need to be copied into the project directory.

### Selecting a Dataset Image

1. Open the Image Upload page.
2. Select `Choose from dataset`.
3. Enter the path to the main dataset directory.
4. Select the desired class and image.

### Evaluating the Test Dataset

From the Results page, provide the same main dataset directory path to evaluate the models using the images inside its `test` folder.

## Feature Processing Pipeline

The project uses a consistent image preprocessing and feature extraction pipeline for training and prediction.

### Image Preprocessing

- Images are decoded and converted into the required image format.
- A center crop is applied to obtain a square image.
- Images are resized to `128 × 128`.
- Gray-world white balancing is applied to reduce color variations.

### Feature Extraction

The following features are extracted from each processed image:

| Feature Type | Description | Number of Features |
|---|---|---:|
| HSV Histogram | Color distribution in HSV color space | 56 |
| Color Moments | Mean and standard deviation from HSV and Lab color spaces | 12 |
| HOG | Histogram of Oriented Gradients for shape and edge information | 1,764 |
| LBP | Local Binary Patterns for texture information | 28 |
| **Total** | | **1,860** |

### Feature Scaling and Dimensionality Reduction

- `StandardScaler` is used to standardize the extracted features.
- `PCA` is applied after scaling.
- PCA retains 95% of the variance in the training features.
- The fitted preprocessing pipeline is saved and reused during prediction to maintain compatibility with the trained models.

## Machine Learning Models

### K-Nearest Neighbors (KNN)

KNN is a supervised classification algorithm that predicts a vegetable class based on the nearest training samples.

The training script evaluates different values of K and selects the best configuration using validation data.

### Support Vector Machine (SVM)

SVM is a supervised classification algorithm that uses an RBF kernel to distinguish between vegetable classes.

The training script evaluates different hyperparameter configurations and selects the best one using validation data.

### K-Means

K-Means is an unsupervised clustering algorithm.

It groups images into clusters. A saved cluster-to-class mapping is used to associate each cluster with a vegetable class name for display and evaluation.

The mapped cluster name should not be interpreted as a supervised classification prediction.

## Important Notes

- The application uses the existing trained model files. Running the interface does not retrain or modify the models.
- KNN and SVM are supervised classification models, while K-Means is an unsupervised clustering model.
- The K-Means class name is obtained through the saved cluster mapping.
- The SVM model does not provide reliable prediction probabilities in the current implementation. Therefore, the interface does not display an artificial confidence score.
- Test-set evaluation results depend on the actual images available in the selected dataset.
- Evaluation results are not fabricated when a valid dataset path is not provided.
- The `reports/` directory contains pre-existing reports. The interface generates evaluation outputs for display and download; it does not automatically overwrite the existing CSV files.
- The saved models and preprocessing artifacts must be compatible with the installed library versions.
- `scikit-learn==1.7.2` is pinned in `requirements.txt` to match the version used when saving the project artifacts and reduce compatibility risks.

## Project Workflow

The general project workflow is:

1. Load the trained models and preprocessing artifacts.
2. Upload an image or select one from the dataset.
3. Preprocess the image using the shared feature extraction pipeline.
4. Extract the 1,860 image features.
5. Apply the saved StandardScaler and PCA transformations.
6. Generate predictions using KNN, SVM, and K-Means.
7. Display and compare the model outputs.
8. Evaluate the models on the test dataset when requested.
9. Display performance metrics and allow report downloads.

## Requirements

The project dependencies are listed in `requirements.txt`.

The main libraries include:

- Streamlit
- NumPy
- Pandas
- Pillow
- OpenCV
- scikit-image
- scikit-learn
- Joblib
- SciPy

Install all required packages using:

```powershell
pip install -r requirements.txt
```

## Running the Project

After installing the dependencies and ensuring that the trained model files are available in the `models/` directory, run:

```powershell
streamlit run app.py
```

The VegClassify interface will then be available through the local Streamlit URL displayed in the terminal.
