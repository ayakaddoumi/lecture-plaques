"""Normalisation d'un caractère segmenté et calcul de ses descripteurs.

La même fonction `normalize_char` sert aux caractères synthétiques
(entraînement) et aux caractères découpés sur les vraies plaques (inférence) :
les deux passent donc par exactement la même transformation.
"""
import cv2
import numpy as np
from skimage.feature import hog

from .config import CHAR_SIZE


def normalize_char(binary_char: np.ndarray, size: int = CHAR_SIZE) -> np.ndarray:
    """Caractère binaire (blanc sur noir) -> image size x size centrée,
    proportions conservées, marge de 2 px."""
    ys, xs = np.nonzero(binary_char)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    c = binary_char[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = c.shape
    inner = size - 4
    scale = inner / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    c = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = c
    return out


def pixel_features(chars: np.ndarray) -> np.ndarray:
    """Descripteur « pixels » : caractère réduit en 16x16, valeurs dans [0, 1]."""
    small = [cv2.resize(c, (16, 16), interpolation=cv2.INTER_AREA) for c in chars]
    return np.asarray(small, np.float32).reshape(len(chars), -1) / 255.0


def hog_features(chars: np.ndarray) -> np.ndarray:
    """Descripteur HOG : 9 orientations, cellules 7x7, blocs 2x2 -> 324 valeurs."""
    return np.asarray([
        hog(c, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True)
        for c in chars
    ], np.float32)


def extract(chars: np.ndarray, kind: str) -> np.ndarray:
    if kind == "pixels":
        return pixel_features(chars)
    if kind == "hog":
        return hog_features(chars)
    if kind == "hog+pixels":
        return np.hstack([hog_features(chars), pixel_features(chars)])
    raise ValueError(kind)
