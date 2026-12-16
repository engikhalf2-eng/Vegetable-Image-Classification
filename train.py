"""Retrain KNN / SVM / K-Means so they generalise to EXTERNAL photos.

Usage:
    python train_fixed.py --data "D:/.../Vegetable Images" [--external ./external_test] [--aug 2]

--data      folder that contains train/ validation/ test/ (Kaggle layout)
--external  OPTIONAL folder  external_test/<ClassName>/*.jpg  with ~10-20 phone/Google photos per class.
            This is the only honest measure of real-world accuracy.
Outputs go to ./models  (same file names the Streamlit app already loads).
"""
import argparse, os, sys, time, random
from pathlib import Path
import numpy as np, joblib, cv2
from collections import Counter, defaultdict
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, classification_report, adjusted_rand_score, normalized_mutual_info_score
from feature_extraction import extract_features_bgr, preprocess, extract_core, EXPECTED_FEATURES

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SEED = 42
rng = np.random.default_rng(SEED); random.seed(SEED)


def read(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError(path)
    return img


def list_images(root):
    items = []
    for split in ("train", "validation", "test"):
        d = Path(root) / split
        if not d.is_dir(): continue
        for cls in sorted(p.name for p in d.iterdir() if p.is_dir()):
            for f in sorted((d / cls).iterdir()):
                if f.suffix.lower() in EXT: items.append((f, cls, split))
    return items


# ---------- 1. near-duplicate groups (the likely cause of "k=1 is best") ----------
def dhash(img, n=16):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    def h(x):
        s = cv2.resize(x, (n + 1, n), interpolation=cv2.INTER_AREA)
        return (s[:, 1:] > s[:, :-1]).flatten()
    a = h(g); b = h(cv2.flip(g, 1))             # flip-invariant
    return a if a.tobytes() < b.tobytes() else b

def group_duplicates(hashes, thresh=10):
    n = len(hashes); parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    H = np.array(hashes, dtype=bool)
    nb = 8; L = H.shape[1] // nb            # pigeonhole: hamming<=thresh(<nb) => some chunk equal
    for c in range(nb):
        buckets = defaultdict(list)
        for i in range(n): buckets[H[i, c*L:(c+1)*L].tobytes()].append(i)
        for ids in buckets.values():
            if len(ids) < 2: continue
            for j in ids[1:]:
                if (H[ids[0]] != H[j]).sum() <= thresh: parent[find(j)] = find(ids[0])
    return np.array([find(i) for i in range(n)])


# ---------- 2. augmentation (TRAIN only) ----------
def augment(img, pool=None):
    """pool = list of other same-class images (used to fake 'pile of vegetables' photos)."""
    h, w = img.shape[:2]
    r = random.random()
    if pool and r < 0.25:                         # 2x2 mosaic of same-class images (piles, many pieces)
        tiles = [img] + [random.choice(pool) for _ in range(3)]
        tiles = [cv2.resize(cv2.flip(t, 1) if random.random() < .5 else t, (w // 2, h // 2)) for t in tiles]
        img = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    elif r < 0.60:                                # random close-up crop (zoom on skin / texture)
        s = random.uniform(0.35, 0.9); cw, ch = int(w * s), int(h * s * random.uniform(.8, 1.2))
        ch = min(ch, h); x0 = random.randint(0, w - cw); y0 = random.randint(0, h - ch)
        img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h))
    if random.random() < .5: img = cv2.flip(img, 1)
    ang = random.uniform(-30, 30); sc = random.uniform(1.0, 1.3)
    M = cv2.getRotationMatrix2D((w/2, h/2), ang, sc)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    f = img.astype(np.float32)
    f = f * random.uniform(.65, 1.35) + random.uniform(-30, 30)               # brightness/contrast
    f *= np.array([random.uniform(.85, 1.15) for _ in range(3)], np.float32)  # colour cast
    if random.random() < .35: f = cv2.GaussianBlur(f, (0, 0), random.uniform(.5, 2.0))
    if random.random() < .3: f += rng.normal(0, 7, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def feats_from_img(img): return extract_core(preprocess(img))


def gap_report(name, model, Xtr, ytr, Xva, yva):
    tr, va = model.score(Xtr, ytr), model.score(Xva, yva)
    flag = "OVERFITTING" if tr - va > 0.08 else ("UNDERFITTING" if va < 0.70 else "ok")
    print(f"  {name:8s} train={tr:.3f} val={va:.3f} gap={tr-va:+.3f}  -> {flag}")
    return va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--external", default=None)
    ap.add_argument("--aug", type=int, default=2, help="augmented copies per TRAIN image")
    ap.add_argument("--out", default="models"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)

    items = list_images(a.data)
    if a.limit: random.shuffle(items); items = items[:a.limit]
    class_names = sorted({c for _, c, _ in items}); cid = {c: i for i, c in enumerate(class_names)}
    print(f"{len(items)} images, {len(class_names)} classes")

    # load once (small), hash, features
    imgs_small, hashes, X, y, orig_split = [], [], [], [], []
    for k, (p, c, s) in enumerate(items):
        im = read(p); hashes.append(dhash(im)); X.append(feats_from_img(im))
        y.append(cid[c]); orig_split.append(s)
        imgs_small.append(cv2.resize(im, (160, 160)))   # kept only for augmentation
        if k % 2000 == 0: print(f"  features {k}/{len(items)}", flush=True)
    X = np.array(X, np.float32); y = np.array(y); orig_split = np.array(orig_split)

    # ---------- 3. leakage check + clean re-split ----------
    groups = group_duplicates(hashes)
    leak = 0
    for g in np.unique(groups):
        if len(set(orig_split[groups == g])) > 1: leak += 1
    n_dup = len(groups) - len(np.unique(groups))
    print(f"[leakage] near-duplicates found: {n_dup}; groups spanning >1 original split: {leak}")
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    folds = [te for _, te in sgkf.split(X, y, groups)]
    te_idx, va_idx = folds[0], folds[1]
    tr_idx = np.concatenate(folds[2:])
    print(f"clean split  train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} (grouped: no duplicate crosses splits)")

    Xtr, ytr = X[tr_idx], y[tr_idx]
    if a.aug > 0:
        aug_X, aug_y = [], []
        by_class = defaultdict(list)
        for i in tr_idx: by_class[y[i]].append(imgs_small[i])
        for n_done, i in enumerate(tr_idx):
            for _ in range(a.aug):
                aug_X.append(feats_from_img(augment(imgs_small[i], by_class[y[i]]))); aug_y.append(y[i])
            if n_done % 3000 == 0: print(f"  augment {n_done}/{len(tr_idx)}", flush=True)
        Xtr = np.vstack([Xtr, np.array(aug_X, np.float32)]); ytr = np.concatenate([ytr, aug_y])
        print(f"train after augmentation: {len(Xtr)}")
    Xva, yva, Xte, yte = X[va_idx], y[va_idx], X[te_idx], y[te_idx]

    # ---------- 4. preprocessing fitted on TRAIN only ----------
    prep = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=0.95, random_state=SEED))])
    Ztr = prep.fit_transform(Xtr); Zva = prep.transform(Xva); Zte = prep.transform(Xte)
    print(f"PCA: {EXPECTED_FEATURES} -> {Ztr.shape[1]} dims (95% variance)")

    # ---------- 5. model selection on VALIDATION (never on test) ----------
    print("\nSVM search"); best = (-1, None)
    for C in (3, 10):
        for g in ("scale", 0.3 / Ztr.shape[1]):
            m = SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced").fit(Ztr, ytr)
            v = m.score(Zva, yva); print(f"  C={C} gamma={g}  val={v:.3f}")
            if v > best[0]: best = (v, m)
    svm = best[1]; svm_params = dict(C=svm.C, gamma=str(svm.gamma))

    print("\nKNN search (k>=5, distance weighted; k=1 just memorises)")
    best = (-1, None)
    for k in (5, 7, 9, 15, 21):
        m = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1).fit(Ztr, ytr)
        v = m.score(Zva, yva); print(f"  k={k} val={v:.3f}")
        if v > best[0]: best = (v, m)
    knn = best[1]

    print("\nOver/under-fitting check"); 
    sub = rng.choice(len(Ztr), min(len(Ztr), 6000), replace=False)
    gap_report("SVM", svm, Ztr[sub], ytr[sub], Zva, yva); gap_report("KNN", knn, Ztr[sub], ytr[sub], Zva, yva)

    # ---------- 6. K-Means: k = n_classes, ONE cluster per class (Hungarian) ----------
    km = KMeans(n_clusters=len(class_names), n_init=20, random_state=SEED).fit(Ztr)
    cost = np.zeros((km.n_clusters, len(class_names)))
    for c, l in zip(km.labels_, ytr): cost[c, l] -= 1
    r, c = linear_sum_assignment(cost)
    cluster_to_label = {int(i): class_names[j] for i, j in zip(r, c)}
    kte = km.predict(Zte)
    km_acc = np.mean([cluster_to_label[k] == class_names[t] for k, t in zip(kte, yte)])
    print(f"\nK-Means  ARI={adjusted_rand_score(yte, kte):.3f} NMI={normalized_mutual_info_score(yte, kte):.3f} mapped-acc={km_acc:.3f} (unsupervised: expect low)")

    # ---------- 7. final TEST (touched once) ----------
    print("\nTEST (clean, duplicate-free split)")
    for n, m in (("KNN", knn), ("SVM", svm)):
        print(f"  {n}: {accuracy_score(yte, m.predict(Zte)):.4f}")
    print(classification_report(yte, svm.predict(Zte), target_names=class_names, digits=3))

    # ---------- 8. EXTERNAL photos = the real test ----------
    if a.external and Path(a.external).is_dir():
        ex, ey = [], []
        for cls in class_names:
            d = Path(a.external) / cls
            if d.is_dir():
                for f in d.iterdir():
                    if f.suffix.lower() in EXT: ex.append(extract_features_bgr(read(f))[0]); ey.append(cid[cls])
        if ex:
            Ze = prep.transform(np.array(ex)); ey = np.array(ey)
            print(f"EXTERNAL ({len(ey)} photos): KNN={knn.score(Ze,ey):.3f} SVM={svm.score(Ze,ey):.3f}")

    joblib.dump(prep, f"{a.out}/feature_scaler.pkl")          # name kept: app calls .transform()
    joblib.dump(knn, f"{a.out}/knn_vegetable_model.pkl"); joblib.dump(svm, f"{a.out}/svm_final.joblib")
    joblib.dump(km, f"{a.out}/kmeans_final.joblib"); joblib.dump(cluster_to_label, f"{a.out}/cluster_to_label.joblib")
    np.save(f"{a.out}/class_names.npy", np.array(class_names))
    import json
    json.dump({"test_images": int(len(yte)), "svm_test_acc": float(accuracy_score(yte, svm.predict(Zte))),
               "knn_test_acc": float(accuracy_score(yte, knn.predict(Zte))), "kmeans_ari": float(adjusted_rand_score(yte, kte)),
               "kmeans_nmi": float(normalized_mutual_info_score(yte, kte)), "svm": svm_params,
               "knn_k": int(knn.n_neighbors), "kmeans_k": int(km.n_clusters), "pca_dims": int(Ztr.shape[1])},
              open(f"{a.out}/model_info.json", "w"), indent=2)
    print(f"saved to {a.out}/  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
