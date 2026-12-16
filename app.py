
from pathlib import Path
import io
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    silhouette_score,
)

from feature_extraction import decode_image, extract_features_bgr, EXPECTED_FEATURES as N
from model_loader import load_artifacts


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Vegetable Classification",
    page_icon="🥕",
    layout="wide"
)

st.title("🥕 Vegetable Image Classification")

st.caption(
    "Traditional Machine Learning — KNN, SVM and K-Means"
)

st.write(
    "Upload a vegetable image, test a selected dataset image, "
    "or evaluate the trained models on the complete test dataset. "
    "All models use the same handcrafted features (then scaling + PCA)."
)


# =========================================================
# PROJECT SETTINGS
# =========================================================

DEFAULT_DATASET = (
    r"D:\project  Pattern\dataset\archive (1)\Vegetable Images"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource(show_spinner="Loading trained models...")
def get_models():
    return load_artifacts()


try:
    models = get_models()

except Exception as exc:
    st.error(f"Could not load the project models: {exc}")

    st.info(
        "Make sure all trained model files are present "
        "inside the models folder."
    )

    st.stop()


# =========================================================
# SIDEBAR SETTINGS
# =========================================================

with st.sidebar:

    st.header("Settings")

    selected = st.selectbox(
        "Choose algorithm",
        [
            "Compare all",
            "KNN",
            "SVM",
            "K-Means"
        ]
    )

    source_mode = st.radio(
        "Image source",
        [
            "Upload image",
            "Test from Dataset"
        ]
    )

    st.caption(
        "Feature pipeline: "
        "HSV histograms (56) + colour moments (12) + HOG (1764) + LBP (28)"
    )


# =========================================================
# IMAGE INPUT
# =========================================================

raw = None

if source_mode == "Upload image":

    uploaded = st.file_uploader(
        "Upload a vegetable image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp"
        ]
    )

    if uploaded is not None:
        raw = uploaded.getvalue()


else:

    dataset_root = Path(
        st.sidebar.text_input(
            "Dataset folder",
            value=DEFAULT_DATASET
        )
    )

    split = st.selectbox(
        "Dataset split",
        [
            "test",
            "validation"
        ]
    )

    split_dir = dataset_root / split

    if split_dir.is_dir():

        available_classes = sorted(
            p.name
            for p in split_dir.iterdir()
            if p.is_dir()
        )

        if available_classes:

            chosen_class = st.selectbox(
                "Vegetable class",
                available_classes
            )

            class_dir = split_dir / chosen_class

            image_files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in IMAGE_EXTENSIONS
            )

            if image_files:

                chosen_image = st.selectbox(
                    "Choose image",
                    image_files,
                    format_func=lambda p: p.name
                )

                raw = chosen_image.read_bytes()

                st.caption(
                    "Ground-truth folder label: "
                    f"**{chosen_class.replace('_', ' ')}**"
                )

            else:
                st.warning(
                    "No supported images were found in this class folder."
                )

        else:
            st.warning(
                "No class folders were found. Check the dataset path."
            )

    else:
        st.warning(
            "Dataset folder not found. Check the path."
        )


# =========================================================
# SINGLE IMAGE PREDICTION
# =========================================================

if raw is not None:

    try:

        image_bgr = decode_image(raw)

        rgb_preview = Image.open(
            io.BytesIO(raw)
        ).convert("RGB")

        features = extract_features_bgr(image_bgr)

        scaled = models["scaler"].transform(features)

        left, right = st.columns([1, 1.4])

        with left:

            st.image(
                rgb_preview,
                caption="Selected image",
                use_container_width=True
            )

            st.caption(
                f"Extracted feature vector: {features.shape[1]} features"
            )

        results = {}

        # ---------------- KNN ----------------

        if selected in ("Compare all", "KNN"):

            pred = int(
                models["knn"].predict(scaled)[0]
            )

            results["KNN"] = models["class_names"][pred]

        # ---------------- SVM ----------------

        if selected in ("Compare all", "SVM"):

            pred = int(
                models["svm"].predict(scaled)[0]
            )

            results["SVM"] = models["class_names"][pred]

        # ---------------- K-MEANS ----------------

        if selected in ("Compare all", "K-Means"):

            cluster = int(
                models["kmeans"].predict(scaled)[0]
            )

            mapped = models["cluster_to_label"].get(cluster)

            if mapped:
                results["K-Means"] = (
                    f"Cluster {cluster} "
                    f"(associated label: {mapped})"
                )

            else:
                results["K-Means"] = (
                    f"Cluster {cluster} "
                    "(no associated label)"
                )

        # ---------------- DISPLAY RESULTS ----------------

        with right:

            st.subheader("Results")

            if selected == "Compare all":

                cols = st.columns(3)

                for col, (name, prediction) in zip(
                    cols,
                    results.items()
                ):

                    with col:

                        col.metric(
                            name,
                            str(prediction).replace("_", " ")
                        )

                # Compare only supervised classifiers
                if results["KNN"] == results["SVM"]:

                    st.success(
                        "KNN and SVM agree on this image."
                    )

                else:

                    st.warning(
                        "KNN and SVM disagree on this image."
                    )

                st.info(
                    "K-Means is an unsupervised clustering algorithm. "
                    "Its associated vegetable name is not a supervised prediction."
                )

            else:

                name, prediction = next(
                    iter(results.items())
                )

                st.metric(
                    "Predicted / associated vegetable",
                    str(prediction).replace("_", " ")
                )

            st.dataframe(
                pd.DataFrame([
                    {
                        "Algorithm": key,
                        "Output": str(value).replace("_", " ")
                    }
                    for key, value in results.items()
                ]),
                hide_index=True,
                use_container_width=True
            )

    except Exception as exc:

        st.error(
            f"Could not process this image: {exc}"
        )


# =========================================================
# FULL DATASET EVALUATION
# =========================================================

st.divider()

st.header("📊 Full Dataset Evaluation")

st.write(
    "Run KNN and SVM against every image in the test split "
    "using the folder name as the true label. "
    "K-Means is evaluated separately with clustering metrics."
)


# =========================================================
# LABEL NORMALIZATION
# =========================================================

def normalize_label(value):

    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


# =========================================================
# DATASET EVALUATION FUNCTION
# =========================================================

def evaluate_dataset(dataset_root: Path):

    test_dir = dataset_root / "test"

    if not test_dir.is_dir():

        raise FileNotFoundError(
            f"Test folder was not found: {test_dir}"
        )

    class_names = [
        str(x)
        for x in models["class_names"]
    ]

    class_lookup = {
        normalize_label(name): name
        for name in class_names
    }

    class_dirs = sorted(
        p for p in test_dir.iterdir()
        if p.is_dir()
    )

    if not class_dirs:

        raise ValueError(
            "No class subfolders were found inside the test folder."
        )

    samples = []
    errors = []
    all_files = []

    # ---------------- COLLECT IMAGE FILES ----------------

    for class_dir in class_dirs:

        true_label = class_lookup.get(
            normalize_label(class_dir.name)
        )

        if true_label is None:

            errors.append({
                "file": str(class_dir),
                "error": (
                    "Folder name does not match model class_names"
                )
            })

            continue

        for path in sorted(class_dir.rglob("*")):

            if (
                path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ):

                all_files.append(
                    (path, true_label)
                )

    if not all_files:

        raise ValueError(
            "No supported image files were found "
            "in the test class folders."
        )

    # ---------------- EXTRACT FEATURES ----------------

    progress = st.progress(
        0,
        text="Extracting image features..."
    )

    feature_rows = []
    true_labels = []
    file_names = []

    total = len(all_files)

    for index, (path, label) in enumerate(
        all_files,
        start=1
    ):

        try:

            image_bgr = cv2.imread(
                str(path),
                cv2.IMREAD_COLOR
            )

            if image_bgr is None:

                raise ValueError(
                    "OpenCV could not read this image"
                )

            features = extract_features_bgr(
                image_bgr
            )

            feature_rows.append(
                features.ravel()
            )

            true_labels.append(label)

            file_names.append(
                str(path.relative_to(test_dir))
            )

        except Exception as exc:

            errors.append({
                "file": str(path),
                "error": str(exc)
            })

        if index % 10 == 0 or index == total:

            progress.progress(
                index / total,
                text=(
                    f"Extracting features: "
                    f"{index}/{total}"
                )
            )

    if not feature_rows:

        progress.empty()

        raise ValueError(
            "No images could be processed successfully."
        )

    # ---------------- SCALE FEATURES ----------------

    X = np.asarray(
        feature_rows,
        dtype=np.float32
    )

    y_true = np.asarray(
        true_labels,
        dtype=object
    )

    X_scaled = models["scaler"].transform(X)

    progress.progress(
        1.0,
        text="Running KNN, SVM and K-Means..."
    )

    # =====================================================
    # CLASSIFICATION PREDICTIONS
    # =====================================================

    knn_ids = models["knn"].predict(
        X_scaled
    ).astype(int)

    svm_ids = models["svm"].predict(
        X_scaled
    ).astype(int)

    knn_pred = np.asarray(
        [class_names[i] for i in knn_ids],
        dtype=object
    )

    svm_pred = np.asarray(
        [class_names[i] for i in svm_ids],
        dtype=object
    )

    # =====================================================
    # K-MEANS CLUSTERING
    # =====================================================

    cluster_ids = models["kmeans"].predict(
        X_scaled
    ).astype(int)

    # =====================================================
    # CLASSIFICATION METRICS
    # =====================================================

    summary_rows = []
    report_frames = []
    confusion_frames = {}

    for model_name, y_pred in (
        ("KNN", knn_pred),
        ("SVM", svm_pred)
    ):

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=class_names,
                average="weighted",
                zero_division=0
            )
        )

        correct_count = int(
            np.sum(y_pred == y_true)
        )

        incorrect_count = int(
            len(y_true) - correct_count
        )

        summary_rows.append({

            "Model": model_name,

            "Accuracy": accuracy_score(
                y_true,
                y_pred
            ),

            "Weighted Precision": precision,

            "Weighted Recall": recall,

            "Weighted F1-score": f1,

            "Correct Predictions": correct_count,

            "Incorrect Predictions": incorrect_count,

            "Images evaluated": len(y_true)
        })

        # ---------------- CLASSIFICATION REPORT ----------------

        report = classification_report(
            y_true,
            y_pred,
            labels=class_names,
            output_dict=True,
            zero_division=0
        )

        report_df = (
            pd.DataFrame(report)
            .transpose()
            .reset_index(names="Class")
        )

        report_df.insert(
            0,
            "Model",
            model_name
        )

        report_frames.append(report_df)

        # ---------------- CONFUSION MATRIX ----------------

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=class_names
        )

        confusion_frames[model_name] = pd.DataFrame(
            cm,
            index=class_names,
            columns=class_names
        )

    # =====================================================
    # KNN AND SVM AGREEMENT ANALYSIS
    # =====================================================

    agreement_mask = (
        knn_pred == svm_pred
    )

    agreement_count = int(
        np.sum(agreement_mask)
    )

    disagreement_count = int(
        len(agreement_mask) - agreement_count
    )

    agreement_summary = pd.DataFrame([

        {
            "Comparison": "KNN and SVM Agreement",
            "Images": agreement_count,
            "Percentage": (
                agreement_count / len(y_true) * 100
            )
        },

        {
            "Comparison": "KNN and SVM Disagreement",
            "Images": disagreement_count,
            "Percentage": (
                disagreement_count / len(y_true) * 100
            )
        }

    ])

    # =====================================================
    # K-MEANS CLUSTERING METRICS
    # =====================================================

    ari = adjusted_rand_score(
        y_true,
        cluster_ids
    )

    nmi = normalized_mutual_info_score(
        y_true,
        cluster_ids
    )

    silhouette = np.nan

    unique_clusters = np.unique(
        cluster_ids
    )

    if (
        1 < len(unique_clusters)
        < len(cluster_ids)
    ):

        try:

            silhouette = silhouette_score(
                X_scaled,
                cluster_ids,
                sample_size=min(
                    2000,
                    len(cluster_ids)
                ),
                random_state=42
            )

        except Exception:

            silhouette = np.nan

    clustering_summary = pd.DataFrame([{

        "Model": "K-Means",

        "Clusters found": len(unique_clusters),

        "ARI": ari,

        "NMI": nmi,

        "Silhouette Score": silhouette,

        "Images evaluated": len(y_true)

    }])

    # =====================================================
    # INDIVIDUAL IMAGE PREDICTIONS
    # =====================================================

    predictions_df = pd.DataFrame({

        "Image": file_names,

        "Actual": y_true,

        "KNN Prediction": knn_pred,

        "KNN Correct": knn_pred == y_true,

        "SVM Prediction": svm_pred,

        "SVM Correct": svm_pred == y_true,

        "KNN and SVM Agree": agreement_mask,

        "KMeans Cluster": cluster_ids

    })

    # =====================================================
    # PROCESSING ERRORS
    # =====================================================

    errors_df = pd.DataFrame(
        errors,
        columns=[
            "file",
            "error"
        ]
    )

    progress.empty()

    return (

        pd.DataFrame(summary_rows),

        clustering_summary,

        pd.concat(
            report_frames,
            ignore_index=True
        ),

        confusion_frames,

        predictions_df,

        errors_df,

        agreement_summary
    )


# =========================================================
# EVALUATION SETTINGS
# =========================================================

with st.expander(
    "Evaluation settings",
    expanded=True
):

    eval_root_text = st.text_input(
        "Dataset root folder",
        value=DEFAULT_DATASET,
        key="eval_dataset_root"
    )

    st.caption(
        "Expected structure: "
        "Vegetable Images/test/ClassName/image.jpg"
    )

    run_evaluation = st.button(
        "▶ Run evaluation on the complete TEST dataset",
        type="primary"
    )


# =========================================================
# RUN EVALUATION
# =========================================================

if run_evaluation:

    try:

        with st.spinner(
            "Evaluating all test images. "
            "This may take a few minutes..."
        ):

            (
                summary_df,
                cluster_df,
                report_df,
                confusion_dfs,
                predictions_df,
                errors_df,
                agreement_df
            ) = evaluate_dataset(
                Path(eval_root_text)
            )

        st.session_state["veg_eval_results"] = {

            "summary": summary_df,

            "cluster": cluster_df,

            "report": report_df,

            "confusion": confusion_dfs,

            "predictions": predictions_df,

            "errors": errors_df,

            "agreement": agreement_df
        }

        st.success(
            f"Evaluation completed: "
            f"{len(predictions_df)} images processed."
        )

    except Exception as exc:

        st.error(
            f"Evaluation could not be completed: {exc}"
        )


# =========================================================
# DISPLAY EVALUATION RESULTS
# =========================================================

if "veg_eval_results" in st.session_state:

    result = st.session_state["veg_eval_results"]

    # ---------------- CLASSIFICATION RESULTS ----------------

    st.subheader(
        "Classification results — KNN and SVM"
    )

    st.dataframe(
        result["summary"].style.format({

            "Accuracy": "{:.4f}",

            "Weighted Precision": "{:.4f}",

            "Weighted Recall": "{:.4f}",

            "Weighted F1-score": "{:.4f}"

        }),
        hide_index=True,
        use_container_width=True
    )

    # ---------------- AGREEMENT RESULTS ----------------

    st.subheader(
        "KNN vs SVM Agreement Analysis"
    )

    st.dataframe(
        result["agreement"].style.format({
            "Percentage": "{:.2f}%"
        }),
        hide_index=True,
        use_container_width=True
    )

    # ---------------- K-MEANS RESULTS ----------------

    st.subheader(
        "K-Means clustering results"
    )

    st.dataframe(
        result["cluster"].style.format({

            "ARI": "{:.4f}",

            "NMI": "{:.4f}",

            "Silhouette Score": "{:.4f}"

        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Do not compare K-Means ARI/NMI/Silhouette directly "
        "with classifier Accuracy. K-Means cluster IDs are not class labels."
    )

    # ---------------- PER CLASS REPORT ----------------

    st.subheader(
        "Per-class classification report"
    )

    st.dataframe(
        result["report"],
        hide_index=True,
        use_container_width=True
    )

    # ---------------- CONFUSION MATRICES ----------------

    for model_name, cm_df in result["confusion"].items():

        with st.expander(
            f"{model_name} Confusion Matrix"
        ):

            st.dataframe(
                cm_df,
                use_container_width=True
            )

    # ---------------- INDIVIDUAL PREDICTIONS ----------------

    with st.expander(
        "Individual image predictions"
    ):

        st.dataframe(
            result["predictions"],
            hide_index=True,
            use_container_width=True
        )

    # ---------------- PROCESSING ERRORS ----------------

    if not result["errors"].empty:

        with st.expander(
            "Images skipped because of read/processing errors"
        ):

            st.dataframe(
                result["errors"],
                hide_index=True,
                use_container_width=True
            )

    else:

        st.success(
            "No image processing errors were detected."
        )

    # =====================================================
    # EXPORT COMPLETE EVALUATION REPORT
    # =====================================================

    bundle = io.BytesIO()

    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as zf:

        zf.writestr(
            "classification_summary.csv",
            result["summary"].to_csv(index=False)
        )

        zf.writestr(
            "knn_svm_agreement.csv",
            result["agreement"].to_csv(index=False)
        )

        zf.writestr(
            "kmeans_clustering_metrics.csv",
            result["cluster"].to_csv(index=False)
        )

        zf.writestr(
            "per_class_report.csv",
            result["report"].to_csv(index=False)
        )

        zf.writestr(
            "predictions_all_images.csv",
            result["predictions"].to_csv(index=False)
        )

        zf.writestr(
            "processing_errors.csv",
            result["errors"].to_csv(index=False)
        )

        for model_name, cm_df in result["confusion"].items():

            zf.writestr(
                f"{model_name.lower()}_confusion_matrix.csv",
                cm_df.to_csv()
            )

    st.download_button(

        "⬇ Download complete evaluation report (ZIP)",

        data=bundle.getvalue(),

        file_name="vegetable_full_test_evaluation.zip",

        mime="application/zip"

    )


# =========================================================
# MODEL INFORMATION
# =========================================================

with st.expander("Model information"):

    st.write(
        "**KNN:** K=1, Euclidean distance, uniform weights."
    )

    st.write(
        "**SVM:** RBF kernel, C=10, gamma=scale, probability=False."
    )

    st.write(
        "**K-Means:** 20 clusters, n_init=10, random_state=42."
    )

    st.write(
        "**Shared feature size:** "
        f"{N:,} dimensions "
        "(56 HSV histogram + 12 colour moments + 1,764 HOG + 28 LBP)."
    )
