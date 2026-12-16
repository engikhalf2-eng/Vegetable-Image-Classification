from pathlib import Path
import io
import zipfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, classification_report,
    confusion_matrix, normalized_mutual_info_score,
    precision_recall_fscore_support, silhouette_score,
)

from feature_extraction import decode_image, extract_features_bgr
from model_loader import load_artifacts


# ------------------------------ Configuration ------------------------------
st.set_page_config(
    page_title="VegClassify | Vegetable AI",
    page_icon="🥦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DATASET = r"D:\project  Pattern\dataset\archive (1)\Vegetable Images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "selected_image_bytes" not in st.session_state:
    st.session_state.selected_image_bytes = None
if "selected_image_name" not in st.session_state:
    st.session_state.selected_image_name = None
if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None
if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None
if "dataset_path" not in st.session_state:
    st.session_state.dataset_path = DEFAULT_DATASET


# ---------------------------------- Styling ---------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root { --purple:#7044C6; --purple-dark:#5D35B5; --ink:#171522; --muted:#6E6880; --line:#DDE4EF; --lav:#EDE3FF; --blue:#EFF6FF; }
html, body, [class*="css"] { font-family:Inter,sans-serif; }
.stApp { background:#EFF6FF; color:var(--ink); }
.block-container { max-width:1500px; padding-top:1.25rem; padding-bottom:2.5rem; }
[data-testid="stSidebar"] { background:#E9DEFF; border-right:1px solid #DCCDFB; }
[data-testid="stSidebar"] > div { padding-top:1.2rem; }
.brand { text-align:center; font-size:25px; font-weight:800; color:#181326; padding:5px 3px 4px; }
.brand span { color:#7044C6; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { text-align:center; color:#55476D; }
.eyebrow { color:#7044C6; font-size:11px; font-weight:800; letter-spacing:1.2px; text-transform:uppercase; }
.page-title { font-size:31px; line-height:1.2; font-weight:800; color:#171522; margin:2px 0 4px; }
.subtle { color:var(--muted); font-size:13px; }
.hero { background:#E9DEFF; border:1px solid #E1D3FF; border-radius:20px; padding:28px 30px; min-height:230px; }
.hero h2 { color:#211934; font-size:25px; line-height:1.18; margin:0 0 8px; }
.hero p { color:#55496B; margin:0; max-width:420px; }
.hero-art { background:#E9DEFF; border-radius:20px; min-height:230px; display:flex; align-items:center; justify-content:center; font-size:76px; }
.metric { background:#F8FBFF; border:1px solid #DCE4F0; border-radius:15px; padding:15px 16px; min-height:112px; text-align:center; box-shadow:0 1px 3px #1b25400a; }
.metric-label { color:#242033; font-size:13px; font-weight:600; }
.metric-value { color:#171522; font-size:27px; font-weight:800; margin-top:7px; }
.metric-note { color:#89839A; font-size:11px; margin-top:2px; }
.panel { background:#F8FBFF; border:1px solid #DCE4F0; border-radius:16px; padding:17px 19px; }
.panel-title { font-size:16px; font-weight:750; color:#262238; margin-bottom:10px; }
.upload-panel { background:#E9DEFF; border:2px dashed #BCA4F1; border-radius:18px; padding:30px 22px; text-align:center; }
.result-pill { background:#F0ECFF; color:#6447C5; border-radius:30px; padding:7px 13px; font-weight:700; display:inline-block; }
div.stButton > button { border-radius:11px; border:1px solid #DDD7F5; font-weight:650; min-height:41px; }
div.stButton > button[kind="primary"] { background:#7044C6; border-color:#7044C6; color:white; }
div.stButton > button[kind="primary"]:hover { background:#5D35B5; border-color:#5D35B5; }
div[data-testid="stFileUploader"] { background:#E9DEFF; border:1.5px dashed #BCA4F1; border-radius:16px; padding:15px; }
[data-testid="stSidebar"] div.stButton > button { border:0; background:transparent; color:#46385E; text-align:left; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"] { background:#7044C6; color:white; }
hr { border-color:#DCE4F0; }
[data-testid="stDataFrame"] { border:1px solid #DCE4F0; border-radius:12px; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# --------------------------------- Helpers ----------------------------------
@st.cache_resource(show_spinner="Loading trained models...")
def get_models():
    return load_artifacts()


def set_page(page):
    st.session_state.page = page


def page_header(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div><div class="page-title">{title}</div><div class="subtle">{subtitle}</div>', unsafe_allow_html=True)


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def predict_image(raw, models):
    image_bgr = decode_image(raw)
    features = extract_features_bgr(image_bgr)
    scaled = models["scaler"].transform(features)
    knn_idx = int(models["knn"].predict(scaled)[0])
    svm_idx = int(models["svm"].predict(scaled)[0])
    cluster_id = int(models["kmeans"].predict(scaled)[0])
    return {
        "image_bgr": image_bgr,
        "knn": models["class_names"][knn_idx],
        "svm": models["class_names"][svm_idx],
        "cluster": cluster_id,
        "cluster_label": models["cluster_to_label"].get(cluster_id),
        "agreement": knn_idx == svm_idx,
    }


def normalize_label(value):
    return str(value).strip().replace(" ", "_").lower()


def evaluate_dataset(dataset_root, models):
    test_dir = Path(dataset_root) / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test folder not found: {test_dir}")

    class_names = list(models["class_names"])
    name_to_index = {normalize_label(name): i for i, name in enumerate(class_names)}
    rows, errors, feature_rows, true_ids = [], [], [], []
    image_paths = [
        p for p in test_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for path in image_paths:
        try:
            label_folder = path.parent.name
            label_idx = name_to_index.get(normalize_label(label_folder))
            if label_idx is None:
                errors.append({"file": str(path), "error": f"Unknown class folder: {label_folder}"})
                continue
            raw = path.read_bytes()
            image_bgr = decode_image(raw)
            features = extract_features_bgr(image_bgr)
            feature_rows.append(features[0])
            true_ids.append(label_idx)
            rows.append({"file": str(path), "true_label": class_names[label_idx]})
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})

    if not feature_rows:
        raise ValueError("No valid test images were found. Check the dataset folder structure.")

    X = models["scaler"].transform(np.asarray(feature_rows, dtype=np.float32))
    y_true = np.asarray(true_ids)
    knn_ids = models["knn"].predict(X).astype(int)
    svm_ids = models["svm"].predict(X).astype(int)
    clusters = models["kmeans"].predict(X).astype(int)
    for i, row in enumerate(rows):
        row.update({
            "knn_prediction": class_names[knn_ids[i]],
            "svm_prediction": class_names[svm_ids[i]],
            "knn_correct": bool(knn_ids[i] == y_true[i]),
            "svm_correct": bool(svm_ids[i] == y_true[i]),
            "models_agree": bool(knn_ids[i] == svm_ids[i]),
            "kmeans_cluster": int(clusters[i]),
            "kmeans_mapped_label": models["cluster_to_label"].get(int(clusters[i])),
        })

    def report_for(pred):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, pred, labels=np.arange(len(class_names)),
            average="weighted", zero_division=0
        )
        return {
            "accuracy": accuracy_score(y_true, pred),
            "precision": p, "recall": r, "f1": f,
            "correct": int((y_true == pred).sum()),
            "wrong": int((y_true != pred).sum()),
        }

    try:
        silhouette = silhouette_score(X, clusters) if len(set(clusters)) > 1 and len(X) > len(set(clusters)) else np.nan
    except Exception:
        silhouette = np.nan

    summary = pd.DataFrame([
        {"Algorithm": "KNN", **report_for(knn_ids)},
        {"Algorithm": "SVM", **report_for(svm_ids)},
    ])
    per_class = pd.DataFrame(classification_report(
        y_true, svm_ids, labels=np.arange(len(class_names)),
        target_names=class_names, output_dict=True, zero_division=0
    )).T.reset_index(names="class_or_metric")
    knn_cm = pd.DataFrame(confusion_matrix(y_true, knn_ids, labels=np.arange(len(class_names))),
                          index=class_names, columns=class_names)
    svm_cm = pd.DataFrame(confusion_matrix(y_true, svm_ids, labels=np.arange(len(class_names))),
                          index=class_names, columns=class_names)
    cluster_metrics = pd.DataFrame([{
        "ARI": adjusted_rand_score(y_true, clusters),
        "NMI": normalized_mutual_info_score(y_true, clusters),
        "Silhouette": silhouette,
        "Number of clusters": len(set(clusters)),
    }])
    agreement = pd.DataFrame([{
        "Total images": len(y_true),
        "Agreement": int((knn_ids == svm_ids).sum()),
        "Disagreement": int((knn_ids != svm_ids).sum()),
        "Agreement percentage": float((knn_ids == svm_ids).mean() * 100),
    }])
    return {
        "summary": summary, "per_class": per_class, "knn_cm": knn_cm,
        "svm_cm": svm_cm, "cluster_metrics": cluster_metrics,
        "agreement": agreement, "predictions": pd.DataFrame(rows),
        "errors": pd.DataFrame(errors),
    }


def make_report_zip(result):
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_DEFLATED) as zf:
        for key, filename in [
            ("summary", "classification_summary.csv"),
            ("agreement", "knn_svm_agreement.csv"),
            ("cluster_metrics", "kmeans_clustering_metrics.csv"),
            ("per_class", "per_class_report.csv"),
            ("predictions", "predictions_all_images.csv"),
            ("errors", "processing_errors.csv"),
            ("knn_cm", "knn_confusion_matrix.csv"),
            ("svm_cm", "svm_confusion_matrix.csv"),
        ]:
            zf.writestr(filename, result[key].to_csv(index=True).encode("utf-8-sig"))
    memory.seek(0)
    return memory.getvalue()


# ---------------------------------- Sidebar ---------------------------------
with st.sidebar:
    st.markdown('<div class="brand">🥦 Veg<span>Classify</span></div>', unsafe_allow_html=True)
    st.caption("VEGETABLE IMAGE INTELLIGENCE")
    st.markdown("---")
    nav_items = [
        ("Dashboard", "⌂", "Dashboard"),
        ("Upload Image", "＋", "Upload Image"),
        ("Results", "▤", "Results"),
        ("Compare Algorithms", "⇄", "Compare Algorithms"),
        ("Settings", "⚙", "Settings"),
    ]
    for label, symbol, target in nav_items:
        if st.button(f"{symbol}   {label}", key=f"nav_{target}",
                     type="primary" if st.session_state.page == target else "secondary",
                     use_container_width=True):
            set_page(target)
            st.rerun()
    st.markdown("---")
    st.markdown("**Model status**")
    try:
        models = get_models()
        st.success("Models loaded")
        st.caption(f"{len(models['class_names'])} vegetable classes · 3 algorithms")
        model_error = None
    except Exception as exc:
        models = None
        model_error = str(exc)
        st.error("Model files are incomplete")
        st.caption(model_error)
    st.markdown("---")
    st.caption("Traditional Machine Learning · KNN · SVM · K-Means")


page = st.session_state.page


# -------------------------------- Dashboard ---------------------------------
if page == "Dashboard":
    page_header("OVERVIEW", "Dashboard", "A clear view of your vegetable image classification project.")
    st.markdown("")
    c1, c2, c3, c4 = st.columns(4)
    _info = {}
    try:
        import json as _json
        _info = _json.load(open(Path(__file__).resolve().parent / "models" / "model_info.json"))
    except Exception:
        pass
    with c1: metric_card("Test Images", f"{_info.get('test_images', 3000):,}", "Clean duplicate-free test split" if _info else "Saved evaluation set")
    with c2: metric_card("Algorithms", "3", "KNN · SVM · K-Means")
    with c3: metric_card("Best Accuracy", f"{_info['svm_test_acc']:.2%}" if _info else "95.37%", "SVM, clean test split" if _info else "Recorded SVM accuracy")
    with c4:
        count = 1 if st.session_state.prediction_results else 0
        metric_card("Recent Analyses", count, "This session")
    st.markdown("")
    hero_left, hero_right = st.columns([1.2, 1], gap="medium")
    with hero_left:
        st.markdown("""
        <div class="hero">
          <div class="eyebrow">WELCOME TO VEGCLASSIFY</div>
          <h2>A Smarter Way to<br>Classify Vegetables</h2>
          <p>Upload a vegetable image and let our machine learning models do the work.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Upload Image   →", type="primary", key="hero_upload"):
            set_page("Upload Image"); st.rerun()
    with hero_right:
        st.image('assets/hero_vegetables.webp', use_container_width=True)
    st.markdown("")
    a, b = st.columns([1.25, 0.85], gap="medium")
    with a:
        st.markdown('<div class="panel"><div class="panel-title">Recent Activities</div><p>🟣 &nbsp; KNN analysis completed</p><p>🟣 &nbsp; SVM analysis completed</p><p>🟣 &nbsp; Dataset loaded successfully</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="panel-title">Quick Actions</div>', unsafe_allow_html=True)
        if st.button("⚡  Upload image", use_container_width=True, key="quick_upload"):
            set_page("Upload Image"); st.rerun()
        if st.button("⇄  Compare algorithms", use_container_width=True, key="quick_compare"):
            set_page("Compare Algorithms"); st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------- Upload Page -------------------------------
elif page == "Upload Image":
    page_header("IMAGE INPUT", "Upload Vegetable Image", "Select an image and let the trained models analyze it.")
    st.markdown("")
    st.markdown('<div class="upload-panel"><div style="font-size:48px;color:#7044C6">☁</div><h3 style="margin:8px 0 4px;color:#211934">Drag & Drop your image here</h3><p style="color:#625777">or choose a file from your device</p></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Browse Files", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="visible")
    if uploaded is not None:
        st.session_state.selected_image_bytes = uploaded.getvalue()
        st.session_state.selected_image_name = uploaded.name
    st.markdown("")
    prev_col, info_col = st.columns([0.8, 1.2], gap="medium")
    with prev_col:
        if st.session_state.selected_image_bytes:
            try:
                preview = Image.open(io.BytesIO(st.session_state.selected_image_bytes)).convert("RGB")
                st.image(preview, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not preview image: {exc}")
        else:
            st.markdown('<div class="panel" style="text-align:center;padding:55px 10px">🖼️<br><b>Image preview</b></div>', unsafe_allow_html=True)
    with info_col:
        st.markdown('<div class="panel" style="min-height:180px">', unsafe_allow_html=True)
        if st.session_state.selected_image_bytes:
            size_kb = len(st.session_state.selected_image_bytes) / 1024
            st.markdown(f'**{st.session_state.selected_image_name}**')
            st.caption(f'{size_kb:.1f} KB · Image selected')
            st.success("Ready to analyze")
        else:
            st.markdown("**No file selected**")
            st.caption("JPG, JPEG, PNG, BMP, WEBP")
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("")
    run_col, clear_col = st.columns([1, 4])
    with run_col:
        run_prediction = st.button("Continue · Analyze image", type="primary",
                                   disabled=(not bool(st.session_state.selected_image_bytes) or models is None),
                                   use_container_width=True)
    with clear_col:
        if st.button("Clear selected image"):
            st.session_state.selected_image_bytes = None
            st.session_state.selected_image_name = None
            st.session_state.prediction_results = None
            st.rerun()
    if st.session_state.selected_image_bytes and models is None:
        st.warning("Image upload and preview are available, but prediction is disabled until the required model files are restored.")
    if run_prediction:
        try:
            with st.spinner("Extracting features and running the models..."):
                result = predict_image(st.session_state.selected_image_bytes, models)
            st.session_state.prediction_results = result
            set_page("Results")
            st.rerun()
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# -------------------------------- Results Page ------------------------------
elif page == "Results":
    page_header("ANALYSIS", "Classification Results", "Review the latest image prediction or evaluate the complete test dataset.")
    result = st.session_state.prediction_results
    if result:
        st.markdown("#### Latest image prediction")
        left, right = st.columns([1, 1.4], gap="large")
        with left:
            st.image(Image.open(io.BytesIO(st.session_state.selected_image_bytes)).convert("RGB"),
                     use_container_width=True)
            st.caption(st.session_state.selected_image_name or "Uploaded image")
        with right:
            st.markdown(f'<div class="panel"><div class="panel-title">Model predictions</div>'
                        f'<p class="subtle">KNN and SVM are supervised classifiers. K-Means is an unsupervised clustering model.</p>'
                        f'<div class="metric-label">KNN prediction</div><div class="metric-value">{result["knn"]}</div><hr>'
                        f'<div class="metric-label">SVM prediction</div><div class="metric-value">{result["svm"]}</div><hr>'
                        f'<div class="metric-label">K-Means cluster</div><div class="metric-value">Cluster {result["cluster"]}</div>'
                        f'<div class="metric-note">Mapped label: {result["cluster_label"] or "Not mapped"}</div></div>',
                        unsafe_allow_html=True)
            if result["agreement"]:
                st.success("KNN and SVM agree on the predicted class.")
            else:
                st.warning("KNN and SVM produced different predictions.")
            st.caption("The K-Means mapped label is an approximate cluster-to-class mapping, not a supervised prediction.")
        if st.button("Analyze another image"):
            set_page("Upload Image"); st.rerun()
    else:
        st.info("No image has been analyzed yet. Open Upload Image to start.")
        if st.button("Go to Upload Image", type="primary"):
            set_page("Upload Image"); st.rerun()

    st.markdown("---")
    st.markdown("#### Full test-dataset evaluation")
    st.caption("The evaluator reads the dataset's test folder and compares KNN and SVM predictions against the class-folder labels.")
    st.session_state.dataset_path = st.text_input("Dataset root folder", value=st.session_state.dataset_path)
    if st.button("Run full evaluation", type="primary", disabled=models is None):
        try:
            with st.spinner("Evaluating images. This may take a while..."):
                st.session_state.evaluation_results = evaluate_dataset(st.session_state.dataset_path, models)
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
    evaluation = st.session_state.evaluation_results
    if evaluation:
        st.markdown("##### Classification summary")
        st.dataframe(evaluation["summary"].style.format({
            "accuracy": "{:.2%}", "precision": "{:.2%}", "recall": "{:.2%}", "f1": "{:.2%}"
        }), use_container_width=True, hide_index=True)
        st.markdown("##### KNN / SVM agreement")
        st.dataframe(evaluation["agreement"], use_container_width=True, hide_index=True)
        st.markdown("##### K-Means clustering metrics")
        st.dataframe(evaluation["cluster_metrics"], use_container_width=True, hide_index=True)
        with st.expander("Per-class report"):
            st.dataframe(evaluation["per_class"], use_container_width=True, hide_index=True)
        with st.expander("Confusion matrices"):
            st.markdown("**KNN**"); st.dataframe(evaluation["knn_cm"], use_container_width=True)
            st.markdown("**SVM**"); st.dataframe(evaluation["svm_cm"], use_container_width=True)
        with st.expander("Predictions and processing errors"):
            st.dataframe(evaluation["predictions"], use_container_width=True, hide_index=True)
            if not evaluation["errors"].empty:
                st.dataframe(evaluation["errors"], use_container_width=True, hide_index=True)
            else:
                st.success("No image-processing errors.")
        st.download_button("Download evaluation reports (ZIP)", data=make_report_zip(evaluation),
                           file_name="vegclassify_evaluation_reports.zip",
                           mime="application/zip", type="primary")


# ----------------------------- Compare Algorithms --------------------------
elif page == "Compare Algorithms":
    page_header("MODEL COMPARISON", "Compare Algorithms", "Understand how the three trained algorithms behave on the same image.")
    st.markdown("")
    result = st.session_state.prediction_results
    if result:
        st.markdown("#### Same-image comparison")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="panel"><div class="eyebrow">SUPERVISED</div><div class="panel-title">KNN</div>', unsafe_allow_html=True)
            st.markdown(f"### {result['knn']}")
            st.caption("Nearest-neighbor classification")
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="panel"><div class="eyebrow">SUPERVISED</div><div class="panel-title">SVM</div>', unsafe_allow_html=True)
            st.markdown(f"### {result['svm']}")
            st.caption("Support Vector Machine classification")
            st.markdown("</div>", unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="panel"><div class="eyebrow">UNSUPERVISED</div><div class="panel-title">K-Means</div>', unsafe_allow_html=True)
            st.markdown(f"### Cluster {result['cluster']}")
            st.caption(f"Mapped label: {result['cluster_label'] or 'Not mapped'}")
            st.markdown("</div>", unsafe_allow_html=True)
        if result["agreement"]:
            st.success("KNN and SVM agree for this image.")
        else:
            st.warning("KNN and SVM disagree for this image. Check the image and compare dataset-level metrics.")
    else:
        st.info("Upload and analyze an image to compare its predictions here.")
        if st.button("Upload image", type="primary"):
            set_page("Upload Image"); st.rerun()

    if st.session_state.evaluation_results:
        st.markdown("---")
        st.markdown("#### Test-dataset performance")
        st.dataframe(st.session_state.evaluation_results["summary"].style.format({
            "accuracy": "{:.2%}", "precision": "{:.2%}", "recall": "{:.2%}", "f1": "{:.2%}"
        }), use_container_width=True, hide_index=True)
        st.markdown("**K-Means clustering metrics**")
        st.dataframe(st.session_state.evaluation_results["cluster_metrics"], use_container_width=True, hide_index=True)
    else:
        st.info("Run the full test-dataset evaluation from the Results page to see the measured performance comparison.")


# -------------------------------- Settings ----------------------------------
elif page == "Settings":
    page_header("CONFIGURATION", "Settings", "Project paths, model artifacts, and feature-extraction information.")
    st.markdown("")
    st.markdown("#### Dataset")
    st.session_state.dataset_path = st.text_input("Dataset root folder", value=st.session_state.dataset_path)
    st.caption("Expected structure: dataset root / test / class name / image files.")
    st.markdown("---")
    st.markdown("#### Loaded model artifacts")
    artifact_rows = [
        {"Artifact": "KNN", "File": "knn_vegetable_model.pkl", "Role": "Supervised classification"},
        {"Artifact": "SVM", "File": "svm_final.joblib", "Role": "Supervised classification"},
        {"Artifact": "K-Means", "File": "kmeans_final.joblib", "Role": "Unsupervised clustering"},
        {"Artifact": "Scaler + PCA", "File": "feature_scaler.pkl", "Role": "Feature scaling and dimensionality reduction"},
        {"Artifact": "Cluster mapping", "File": "cluster_to_label.joblib", "Role": "Cluster-to-label lookup"},
        {"Artifact": "Class names", "File": "class_names.npy", "Role": "Class label order"},
    ]
    st.dataframe(pd.DataFrame(artifact_rows), use_container_width=True, hide_index=True)
    st.markdown("---")
    st.markdown("#### Feature extraction pipeline")
    f1, f2, f3 = st.columns(3)
    with f1: metric_card("HSV histogram + colour moments", "68", "56 histogram + 12 moments")
    with f2: metric_card("HOG", "1,764", "Shape and edge descriptors")
    with f3: metric_card("LBP", "28", "Two-scale texture histograms")
    st.markdown('<div class="panel"><b>Total feature vector: 1,860 values (then StandardScaler + PCA)</b><p class="subtle">Image resizing and feature extraction are handled by the existing feature_extraction.py module. The UI uses the existing model_loader.py artifacts.</p></div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### Algorithm configuration")
    st.markdown("""
    - **KNN:** K chosen on the validation set (K >= 5), distance-weighted.
    - **SVM:** RBF kernel, C and gamma chosen on the validation set.
    - **K-Means:** 15 clusters on PCA features, one cluster per class (Hungarian mapping).
    """)
    st.caption("These settings reflect the configuration supplied with the project. The UI does not retrain or modify the saved models.")

st.markdown("")
st.caption(f"VegClassify · Vegetable Image Classification · {datetime.now().year}")
