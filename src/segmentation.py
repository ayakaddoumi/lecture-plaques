"""Phase 2b : segmentation des caractères d'une plaque par contours OpenCV.

Étapes :
1. plaque remise à une hauteur fixe, gris + CLAHE (contraste local) ;
2. binarisation (Otsu ou adaptative), texte sombre sur fond clair ou l'inverse ;
3. ouverture / fermeture morphologiques (phase 1) ;
4. cv2.findContours, puis filtrage géométrique des boîtes (hauteur, rapport
   largeur/hauteur, remplissage) ;
5. regroupement en lignes (plaques sur 1 ou 2 lignes) et cohérence des hauteurs ;
6. tri dans l'ordre de lecture.

Les 4 combinaisons binarisation x polarité sont essayées ; on garde celle qui
donne la suite de caractères la plus plausible.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .features import normalize_char
from .preprocessing import binarize, morph_open_close, normalize_plate


@dataclass
class Segmentation:
    gray: np.ndarray                     # plaque normalisée en gris
    binary: np.ndarray                   # binarisation brute retenue
    cleaned: np.ndarray                  # après ouverture / fermeture
    boxes: list = field(default_factory=list)   # (x, y, w, h) dans l'ordre de lecture
    chars: list = field(default_factory=list)   # caractères normalisés 28x28
    rows: list = field(default_factory=list)    # indice de ligne de chaque caractère
    config: str = ""
    score: float = 0.0


def _candidate_boxes(cleaned: np.ndarray):
    """Boîtes candidates (x, y, w, h, coupé) à partir des contours OpenCV.
    `coupé` vaut True pour un morceau issu d'un bloc de caractères collés."""
    H, W = cleaned.shape
    # RETR_CCOMP : on ne garde que les contours extérieurs des formes blanches
    # (hiérarchie parent == -1). Les trous (fond d'un « 0 », caractère sombre
    # entouré de blanc) sont écartés : ils seront trouvés, à l'endroit, par la
    # binarisation de polarité inverse.
    contours, hier = cv2.findContours(cleaned, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    if hier is None:
        return boxes
    for ci, c in enumerate(contours):
        if hier[0][ci][3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.22 * H <= h <= 0.95 * H) or w < 2 or h < 8:
            continue
        # un contour collé au bord gauche/droit est presque toujours le cadre
        if x <= 1 or x + w >= W - 1:
            continue
        ar = w / h
        fill = cv2.countNonZero(cleaned[y:y + h, x:x + w]) / float(w * h)
        if 0.08 <= ar <= 1.15:
            if 0.12 <= fill <= 0.92:
                boxes.append((x, y, w, h, False))
        elif 1.15 < ar <= 4.5 and h <= 0.8 * H and 0.25 <= fill <= 0.75:
            # bloc de plusieurs caractères collés : on le coupe
            for (px, py, pw, ph) in _split_merged(cleaned, x, y, w, h):
                if ph < 0.22 * H or not (0.08 <= pw / ph <= 1.15):
                    continue
                f = cv2.countNonZero(cleaned[py:py + ph, px:px + pw]) / float(pw * ph)
                if 0.12 <= f <= 0.92:
                    boxes.append((px, py, pw, ph, True))
    # supprime les boîtes contenues dans une autre (trous des « 0 », « B »...)
    keep = []
    for i, (x, y, w, h, sp) in enumerate(boxes):
        inside = False
        for j, (X, Y, Wd, Hd, _) in enumerate(boxes):
            if i != j and X <= x and Y <= y and x + w <= X + Wd and y + h <= Y + Hd \
                    and (Wd * Hd > w * h or j < i):
                inside = True
                break
        if not inside:
            keep.append((x, y, w, h, sp))
    return keep


def _split_merged(cleaned, x, y, w, h):
    """Coupe un bloc de caractères collés aux minima de la projection
    verticale (nombre de pixels blancs par colonne). Une coupe n'est faite que
    dans un vrai creux ; sans creux, le bloc est rejeté."""
    crop = cleaned[y:y + h, x:x + w]
    proj = (crop > 0).sum(axis=0).astype(float)
    proj = np.convolve(proj, np.ones(3) / 3, mode="same")
    ref = np.median(proj[proj > 0]) if (proj > 0).any() else 0
    k = int(np.clip(round(w / (0.6 * h)), 2, 8))
    step = w / k
    cuts = [0]
    for i in range(1, k):
        c = i * step
        lo = int(max(cuts[-1] + 0.4 * step, c - 0.35 * step))
        hi = int(min(w - 1, c + 0.35 * step))
        if hi <= lo:
            continue
        m = lo + int(np.argmin(proj[lo:hi + 1]))
        if proj[m] <= 0.45 * ref:
            cuts.append(m)
    if len(cuts) == 1:
        return []
    cuts.append(w)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 3:
            continue
        ys = np.nonzero(crop[:, a:b].any(axis=1))[0]
        if len(ys):
            out.append((x + a, y + int(ys[0]), b - a, int(ys[-1] - ys[0] + 1)))
    return out


def _line_residuals(x, y):
    """Écarts à la droite y = a x + b ajustée par Theil-Sen (pente médiane)."""
    if len(x) < 3:
        return np.abs(y - np.median(y))
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x))
              if abs(x[j] - x[i]) > 1e-6]
    a = float(np.median(slopes)) if slopes else 0.0
    a = float(np.clip(a, -0.5, 0.5))
    b = float(np.median(y - a * x))
    return np.abs(y - (a * x + b))


def _drop_side_band(row, cleaned):
    """Supprime la bande latérale des plaques européennes (« GB », « D »...) :
    une colonne presque pleine, tout à gauche, séparée du texte par un espace."""
    if len(row) < 4:
        return row
    W = cleaned.shape[1]
    x, y, w, h = row[0][:4]
    nx = row[1][0]
    gaps = [row[i + 1][0] - (row[i][0] + row[i][2]) for i in range(len(row) - 1)]
    fill = cv2.countNonZero(cleaned[y:y + h, x:x + w]) / float(w * h)
    h_rest = float(np.median([b[3] for b in row[1:]]))
    looks_like_band = fill > 0.6 or h > 1.1 * h_rest
    if x + w < 0.15 * W and looks_like_band and (nx - (x + w)) > max(2 * np.median(gaps[1:]), 0.15 * h):
        return row[1:]
    return row


def _group_rows(boxes, cleaned):
    """Regroupe les boîtes en lignes, et ne garde dans chaque ligne que les
    boîtes de hauteur et d'alignement cohérents."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    med_h = float(np.median([b[3] for b in boxes]))
    rows, cur = [], [boxes[0]]
    for b in boxes[1:]:
        prev_cy = np.mean([p[1] + p[3] / 2 for p in cur])
        if abs((b[1] + b[3] / 2) - prev_cy) > 0.6 * med_h:
            rows.append(cur)
            cur = [b]
        else:
            cur.append(b)
    rows.append(cur)

    clean_rows = []
    for r in rows:
        h_med = float(np.median([b[3] for b in r]))
        # les caractères d'une ligne partagent une ligne de tête et une ligne de
        # pied : on ajuste ces deux droites (Theil-Sen, robuste aux intrus) et on
        # écarte les boîtes trop éloignées. Une ligne inclinée reste cohérente.
        r = [b for b in r if 0.7 * h_med <= b[3] <= 1.3 * h_med]
        if len(r) >= 2:
            cx = np.array([b[0] + b[2] / 2 for b in r], float)
            top = np.array([b[1] for b in r], float)
            bot = np.array([b[1] + b[3] for b in r], float)
            res_t, res_b = _line_residuals(cx, top), _line_residuals(cx, bot)
            r = [b for b, et, eb in zip(r, res_t, res_b)
                 if et <= 0.15 * h_med and eb <= 0.15 * h_med]
        r = sorted(r, key=lambda b: b[0])
        # supprime les doublons très chevauchants sur l'axe x
        dedup = []
        for b in r:
            if dedup and b[0] < dedup[-1][0] + 0.5 * dedup[-1][2] and b[3] <= dedup[-1][3]:
                continue
            dedup.append(b)
        dedup = _drop_side_band(dedup, cleaned)
        if len(dedup) >= 2:
            clean_rows.append((h_med, dedup))
    if not clean_rows:
        return []
    # la ligne principale est celle des caractères les plus hauts ; on garde
    # les autres lignes si leurs caractères ont une taille comparable
    h_main = max(h for h, _ in clean_rows)
    return [r for h, r in clean_rows if h >= 0.55 * h_main]


def _score(rows, plate_h: int) -> float:
    n = sum(len(r) for r in rows)
    if n == 0:
        return 0.0
    heights = np.array([b[3] for r in rows for b in r], float)
    cv = heights.std() / heights.mean()
    n_split = sum(1 for r in rows for b in r if b[4])
    # une plaque compte en général 4 à 10 caractères ; les morceaux coupés
    # comptent moins qu'un contour isolé (moins fiables)
    plaus = 1.0 if 4 <= n <= 10 else (0.6 if n < 4 else 0.5)
    # les vrais caractères occupent l'essentiel de la hauteur de la plaque ;
    # les petites mentions (ville, site web, trous des « 4 »...) sont pénalisées
    size = float(np.clip(np.median(heights) / (0.5 * plate_h), 0.3, 1.0))
    return (n - 0.4 * n_split) * plaus * (1.0 - min(cv, 0.5)) * size


def _best_config(gray):
    best = None
    for method in ("otsu", "adaptive"):
        for dark_text in (True, False):
            binary = binarize(gray, method, dark_text)
            cleaned = morph_open_close(binary)
            cands = _candidate_boxes(cleaned)
            rows = _group_rows(cands, cleaned)
            s = _score(rows, gray.shape[0])
            if best is None or s > best[0] + 1e-6:
                best = (s, method, dark_text, binary, cleaned, rows, cands)
    return best


def _estimate_angle(boxes) -> float:
    """Inclinaison de la ligne de caractères (degrés), estimée par la pente
    médiane entre centres de boîtes de taille comparable (Theil-Sen)."""
    if len(boxes) < 3:
        return 0.0
    hs = np.array([b[3] for b in boxes], float)
    med = np.median(hs)
    pts = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b in boxes if 0.7 * med <= b[3] <= 1.3 * med]
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = pts[j][0] - pts[i][0]
            dy = pts[j][1] - pts[i][1]
            if abs(dx) > 0.5 * med and abs(dy) < 0.6 * med:
                slopes.append(dy / dx)
    if len(slopes) < 2:
        return 0.0
    return float(np.degrees(np.arctan(np.median(slopes))))


def _rotate(gray, angle):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def segment_characters(plate_bgr: np.ndarray) -> Segmentation:
    gray = normalize_plate(plate_bgr)
    best = _best_config(gray)
    # redressement : si les caractères ne sont pas horizontaux, on tourne la
    # plaque et on recommence ; on garde la version redressée si elle est meilleure
    angle = _estimate_angle(best[6])
    rotated = False
    if 1.5 <= abs(angle) <= 25:
        g2 = _rotate(gray, angle)
        best2 = _best_config(g2)
        if best2[0] >= best[0]:
            gray, best, rotated = g2, best2, True

    s, method, dark_text, binary, cleaned, rows, _ = best
    config = f"{method}/{'texte sombre' if dark_text else 'texte clair'}"
    if rotated:
        config += f"/rot {angle:+.0f}"
    seg = Segmentation(gray=gray, binary=binary, cleaned=cleaned, score=s, config=config)
    for ri, r in enumerate(rows):
        for (x, y, w, h, _) in r:
            seg.boxes.append((x, y, w, h))
            seg.rows.append(ri)
            seg.chars.append(normalize_char(_isolate(cleaned, x, y, w, h)))
    return seg


def _isolate(cleaned, x, y, w, h):
    """Découpe la boîte et ne garde que les composantes qui touchent vraiment
    le caractère (on enlève les morceaux des voisins qui débordent)."""
    crop = cleaned[y:y + h, x:x + w].copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats(crop, 8)
    if n <= 2:
        return crop
    out = np.zeros_like(crop)
    for i in range(1, n):
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if bh >= 0.25 * h or stats[i, cv2.CC_STAT_AREA] >= 0.05 * w * h:
            out[lab == i] = 255
    return out
