"""Fabrication d'un jeu de caractères d'entraînement (0-9, A-Z).

Le dataset Kaggle ne donne que la position des plaques, pas leur texte : il
n'y a donc pas de caractères étiquetés. On les fabrique en dessinant chaque
caractère avec des polices proches de celles des plaques, puis en le dégradant
(rotation, cisaillement, épaisseur du trait, flou, bruit, basse résolution).

Chaque image passe ensuite par la même chaîne que les vrais caractères
découpés : binarisation, ouverture / fermeture, normalisation 28x28.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import CLASSES, FONT_DIRS, FONT_FILES
from .features import normalize_char
from .preprocessing import morph_open_close


def available_fonts() -> list[Path]:
    """Polices de FONT_FILES présentes sur la machine (Windows, Linux ou macOS)."""
    found = []
    for name in FONT_FILES:
        for d in FONT_DIRS:
            if not d.exists():
                continue
            p = d / name
            hits = [p] if p.exists() else list(d.rglob(name))
            if hits:
                found.append(hits[0])
                break
    return found


def render(char: str, font_path: Path, size: int = 64) -> np.ndarray:
    """Caractère noir sur fond blanc, en niveaux de gris."""
    font = ImageFont.truetype(str(font_path), size)
    img = Image.new("L", (size * 2, size * 2), 255)
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = d.textbbox((0, 0), char, font=font)
    d.text(((img.width - (x1 - x0)) / 2 - x0, (img.height - (y1 - y0)) / 2 - y0),
           char, font=font, fill=0)
    return np.array(img)


def degrade(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dégradations aléatoires qui imitent une plaque photographiée."""
    h, w = gray.shape
    # étirement horizontal (polices plus ou moins condensées) + rotation + cisaillement
    sx = rng.uniform(0.7, 1.25)
    ang = np.radians(rng.uniform(-6, 6))
    sh = rng.uniform(-0.18, 0.18)
    A = np.array([[sx * np.cos(ang), -np.sin(ang) + sh, 0],
                  [sx * np.sin(ang), np.cos(ang), 0]], np.float32)
    c = np.array([w / 2, h / 2])
    A[:, 2] = c - A[:, :2] @ c
    g = cv2.warpAffine(gray, A, (w, h), borderValue=255)
    # épaisseur du trait
    r = rng.random()
    k = np.ones((3, 3), np.uint8)
    if r < 0.25:
        g = cv2.erode(g, k)       # trait plus épais (le texte est noir)
    elif r < 0.45:
        g = cv2.dilate(g, k)      # trait plus fin
    # passage en basse résolution puis remise à l'échelle (perte de détails)
    ys, xs = np.nonzero(g < 128)
    if len(ys):
        g = g[max(0, ys.min() - 6):ys.max() + 7, max(0, xs.min() - 6):xs.max() + 7]
    target_h = rng.integers(12, 40)
    scale = target_h / g.shape[0]
    small = cv2.resize(g, (max(3, int(g.shape[1] * scale)), target_h), interpolation=cv2.INTER_AREA)
    up_h = rng.integers(40, 80)  # taille d'un caractère sur une plaque normalisée à 100 px
    g = cv2.resize(small, (max(3, int(small.shape[1] * up_h / target_h)), int(up_h)),
                   interpolation=cv2.INTER_LINEAR)
    # contraste, flou et bruit
    lo, hi = rng.uniform(0, 90), rng.uniform(160, 255)
    g = lo + (g.astype(np.float32) / 255.0) * (hi - lo)
    if rng.random() < 0.6:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.5, 2.0))
    g = g + rng.normal(0, rng.uniform(0, 14), g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


def to_binary_char(gray: np.ndarray) -> np.ndarray:
    """Même traitement que pour les vrais caractères : Otsu (texte sombre ->
    blanc), ouverture / fermeture, normalisation 28x28."""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    b = morph_open_close(b)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    if n > 2:  # on enlève les petites taches de bruit
        H = b.shape[0]
        keep = np.zeros_like(b)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_HEIGHT] >= 0.25 * H or stats[i, cv2.CC_STAT_AREA] >= 30:
                keep[lab == i] = 255
        b = keep
    return normalize_char(b)


def generate(fonts: list[Path], per_font: int, seed: int):
    rng = np.random.default_rng(seed)
    X, y, f_idx = [], [], []
    for fi, fp in enumerate(fonts):
        for ci, ch in enumerate(CLASSES):
            base = render(ch, fp)
            for _ in range(per_font):
                X.append(to_binary_char(degrade(base, rng)))
                y.append(ci)
                f_idx.append(fi)
    return np.asarray(X, np.uint8), np.asarray(y, np.int16), np.asarray(f_idx, np.int16)
