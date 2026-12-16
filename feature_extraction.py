"""Shared feature extraction (v2). Used by BOTH training and the Streamlit app,
so train/inference can never drift apart again.

Changes vs v1:
- center-crop to square (v1 squashed non-square photos -> distorted shapes)
- gray-world white balance (reduces lighting / camera colour cast on external photos)
- HSV + Lab colour stats and histograms (more robust than raw RGB only)
- HOG on 128x128 with CLAHE (v1 used 64x64: too little detail)
- two LBP scales
"""
from __future__ import annotations
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

IMAGE_SIZE = (128, 128)


def decode_image(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)   # drops alpha channel, applies no EXIF rotation
    if image is None:
        raise ValueError("Could not decode the uploaded image. Please use JPG or PNG.")
    return image


def _center_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def _gray_world(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    f *= means.mean() / means
    return np.clip(f, 0, 255).astype(np.uint8)


def preprocess(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image received.")
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.shape[2] == 4:
        image_bgr = image_bgr[:, :, :3]
    img = _center_square(image_bgr)
    img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return _gray_world(img)


def _hist(ch, bins, rng):
    h = cv2.calcHist([ch], [0], None, [bins], rng).flatten()
    return h / (h.sum() + 1e-8)


def extract_core(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    colour = [_hist(hsv[:, :, 0], 24, [0, 180]),
              _hist(hsv[:, :, 1], 16, [0, 256]),
              _hist(hsv[:, :, 2], 16, [0, 256])]
    moments = []
    for space in (hsv, lab):
        for c in range(3):
            ch = space[:, :, c].astype(np.float32) / 255.0
            moments += [ch.mean(), ch.std()]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)
    hog_f = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True)

    lbp1 = local_binary_pattern(g, 8, 1, method="uniform")
    lbp2 = local_binary_pattern(g, 16, 2, method="uniform")
    l1, _ = np.histogram(lbp1.ravel(), bins=np.arange(0, 11), density=True)
    l2, _ = np.histogram(lbp2.ravel(), bins=np.arange(0, 19), density=True)

    return np.concatenate([*colour, moments, hog_f, l1, l2]).astype(np.float32)


EXPECTED_FEATURES = int(extract_core(np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), np.uint8)).shape[0])


def extract_features_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Return shape (1, EXPECTED_FEATURES) float32 (same contract as v1)."""
    feats = extract_core(preprocess(image_bgr))
    return feats.reshape(1, -1)
