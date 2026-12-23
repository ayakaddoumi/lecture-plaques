"""Phase 1 : prétraitement.

- redimensionnement des images à 320x320 avant la détection ;
- opérations morphologiques d'ouverture / fermeture sur la plaque binarisée,
  avant la recherche des contours des caractères.
"""
import cv2
import numpy as np

from .config import IMG_SIZE, MORPH_KERNEL, PLATE_HEIGHT


def resize_320(img: np.ndarray, size: int = IMG_SIZE):
    """Redimensionne l'image en size x size.

    Retourne l'image et les facteurs (sx, sy) qui permettent de ramener une
    boîte prédite sur l'image 320x320 aux coordonnées de l'image d'origine.
    """
    h, w = img.shape[:2]
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out, (w / size, h / size)


def morph_open_close(binary: np.ndarray, kernel=MORPH_KERNEL) -> np.ndarray:
    """Ouverture (supprime les petits points de bruit) puis fermeture
    (rebouche les coupures fines dans les traits des caractères)."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, kernel)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    # fermeture verticale seulement : on ne veut pas coller deux caractères voisins
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel[1]))
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kv)


def normalize_plate(plate_bgr: np.ndarray, height: int = PLATE_HEIGHT) -> np.ndarray:
    """Met la plaque recadrée à une hauteur fixe et renvoie une image en gris
    au contraste égalisé localement (CLAHE)."""
    h, w = plate_bgr.shape[:2]
    width = max(1, int(round(w * height / max(h, 1))))
    width = min(width, height * 8)
    plate = cv2.resize(plate_bgr, (width, height), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)
    return cv2.bilateralFilter(gray, 5, 40, 40)


def binarize(gray: np.ndarray, method: str = "otsu", dark_text: bool = True) -> np.ndarray:
    """Binarise la plaque : caractères en blanc (255) sur fond noir (0)."""
    flag = cv2.THRESH_BINARY_INV if dark_text else cv2.THRESH_BINARY
    if method == "otsu":
        _, b = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
    else:  # adaptatif : robuste aux ombres et aux reflets
        block = (gray.shape[0] // 2) | 1
        b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, block, 10)
    return b
