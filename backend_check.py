"""Portable smoke test for feature extraction and the saved model artifacts."""
import numpy as np

from feature_extraction import extract_features_bgr
from model_loader import load_artifacts


def main():
    print("1. Testing feature extraction...")
    sample = np.zeros((100, 100, 3), dtype=np.uint8)
    features = extract_features_bgr(sample)
    from feature_extraction import EXPECTED_FEATURES
    assert features.shape == (1, EXPECTED_FEATURES)
    assert features.dtype == np.float32
    print("   PASS: feature vector shape is", features.shape)

    print("2. Loading saved model artifacts...")
    artifacts = load_artifacts()
    print("   PASS: loaded", len(artifacts["class_names"]), "classes")

    print("3. Testing inference with all saved models...")
    scaled = artifacts["scaler"].transform(features)
    knn_id = int(artifacts["knn"].predict(scaled)[0])
    svm_id = int(artifacts["svm"].predict(scaled)[0])
    cluster_id = int(artifacts["kmeans"].predict(scaled)[0])

    print("   KNN:", artifacts["class_names"][knn_id])
    print("   SVM:", artifacts["class_names"][svm_id])
    print("   K-Means cluster:", cluster_id)
    print("   K-Means mapped label:", artifacts["cluster_to_label"].get(cluster_id))
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
