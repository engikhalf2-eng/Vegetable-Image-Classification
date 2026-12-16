
"""Load the three trained models and the shared preprocessing artifacts."""

from pathlib import Path

from feature_extraction import EXPECTED_FEATURES

import joblib
import numpy as np


# Project paths
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


def _find_file(filename: str) -> Path:
    """
    Search for a file inside the models folder first,
    then inside the project root.
    """

    candidates = [
        MODEL_DIR / filename,
        ROOT / filename
    ]

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Missing {filename}. Put it in '{MODEL_DIR}' or the project root."
    )


def load_artifacts():
    """
    Load all trained models and preprocessing artifacts,
    then validate that they are compatible.
    """

    # 1. Load trained models
    knn = joblib.load(_find_file("knn_vegetable_model.pkl"))
    svm = joblib.load(_find_file("svm_final.joblib"))
    kmeans = joblib.load(_find_file("kmeans_final.joblib"))

    # 2. Load preprocessing artifacts
    scaler = joblib.load(_find_file("feature_scaler.pkl"))

    # 3. Load K-Means cluster mapping
    cluster_to_label = joblib.load(
        _find_file("cluster_to_label.joblib")
    )

    # 4. Load class names
    class_names = np.load(
        _find_file("class_names.npy"),
        allow_pickle=True
    ).tolist()

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    # 5. Validate feature dimensions
    # scaler is now Pipeline(StandardScaler -> PCA): raw features in, PCA space out
    expected_features = EXPECTED_FEATURES
    if getattr(scaler, "n_features_in_", None) != expected_features:
        raise ValueError(
            f"Scaler expects {getattr(scaler, 'n_features_in_', None)} features, "
            f"feature_extraction produces {expected_features}. Re-run train_fixed.py."
        )
    pca_dim = scaler.transform(np.zeros((1, expected_features), dtype=np.float32)).shape[1]
    expected_features = pca_dim

    models = (
        ("KNN", knn),
        ("SVM", svm),
        ("K-Means", kmeans),
    )

    for name, model in models:

        actual_features = getattr(
            model,
            "n_features_in_",
            None
        )

        if actual_features is None:
            raise ValueError(
                f"{name} does not contain n_features_in_."
            )

        if actual_features != expected_features:
            raise ValueError(
                f"{name} expects {actual_features} features, "
                f"but the project provides {expected_features}."
            )

    # 6. Validate number of classes
    if len(class_names) != 15:
        raise ValueError(
            f"Expected 15 class names, found {len(class_names)}."
        )

    # 7. Validate class names are unique
    if len(set(class_names)) != len(class_names):
        raise ValueError(
            "Duplicate class names found in class_names.npy."
        )

    # 8. Validate KNN and SVM class order
    expected_classes = np.arange(len(class_names))

    for name, model in (
        ("KNN", knn),
        ("SVM", svm)
    ):

        model_classes = getattr(
            model,
            "classes_",
            None
        )

        if model_classes is None:
            raise ValueError(
                f"{name} has no classes_ attribute."
            )

        if not np.array_equal(
            model_classes,
            expected_classes
        ):
            raise ValueError(
                f"{name} class order does not match "
                "class_names.npy."
            )

    # 9. Validate K-Means cluster mapping
    expected_clusters = set(
        range(kmeans.n_clusters)
    )

    actual_clusters = set(
        cluster_to_label.keys()
    )

    if actual_clusters != expected_clusters:
        raise ValueError(
            "K-Means cluster mapping is incomplete "
            "or contains invalid cluster IDs."
        )

    # 10. Validate mapped class names
    if not set(cluster_to_label.values()).issubset(
        set(class_names)
    ):
        raise ValueError(
            "K-Means mapping contains unknown class names."
        )

    # --------------------------------------------------
    # RETURN ARTIFACTS
    # --------------------------------------------------

    return {
        "knn": knn,
        "svm": svm,
        "kmeans": kmeans,
        "scaler": scaler,
        "cluster_to_label": cluster_to_label,
        "class_names": class_names
    }
