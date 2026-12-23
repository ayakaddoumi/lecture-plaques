"""Phase 4 : reconnaissance complète d'une plaque d'immatriculation.

image -> (1) redimensionnement 320x320 -> (2a) YOLOv8n : boîte de la plaque
      -> (2b) segmentation des caractères par contours (après ouverture/fermeture)
      -> (3) classifieur K-NN / SVM sur chaque caractère -> (4) chaîne lue

Usage :
    python -m src.pipeline chemin/image.jpg [--out resultat.jpg]
"""
import argparse
import time
from dataclasses import dataclass, field

import cv2
import joblib
import numpy as np

from .config import CLASSIFIER_PATH, DETECTOR_PATH
from .detection import PlateDetector
from .features import extract
from .segmentation import segment_characters


@dataclass
class PlateResult:
    box: tuple                 # (x1, y1, x2, y2) dans l'image d'origine
    det_score: float
    text: str
    char_boxes: list = field(default_factory=list)
    seg_config: str = ""
    timings_ms: dict = field(default_factory=dict)


class CharClassifier:
    def __init__(self, path=CLASSIFIER_PATH):
        b = joblib.load(path)
        self.model, self.features, self.classes = b["model"], b["features"], b["classes"]
        self.name = f"{b['name']} + {b['features']}"

    def predict(self, chars) -> str:
        if len(chars) == 0:
            return ""
        F = extract(np.asarray(chars), self.features)
        return "".join(self.classes[i] for i in self.model.predict(F))

    def predict_detailed(self, chars, top: int = 3):
        """Pour chaque caractère : la classe prédite et les `top` classes les
        plus probables. K-NN : vote pondéré des voisins ; SVM : probabilités
        calibrées (méthode de Platt, `probability=True` à l'entraînement)."""
        if len(chars) == 0:
            return []
        F = extract(np.asarray(chars), self.features)
        if getattr(self.model, "probability", True):
            P = self.model.predict_proba(F)
        else:  # ancien modèle SVM sans calibration : softmax des scores (indicatif)
            D = self.model.decision_function(F)
            P = np.exp(D - D.max(axis=1, keepdims=True))
            P /= P.sum(axis=1, keepdims=True)
        pred = self.model.predict(F)
        cls = list(getattr(self.model, "classes_", range(len(self.classes))))
        out = []
        for p, k in zip(P, pred):
            order = np.argsort(p)[::-1][:top]
            out.append({"label": self.classes[k],
                        "alternatives": [{"label": self.classes[cls[i]], "score": round(float(p[i]), 3)}
                                         for i in order]})
        return out


class PlateRecognizer:
    def __init__(self, detector_path=DETECTOR_PATH, classifier_path=CLASSIFIER_PATH):
        self.detector = PlateDetector(detector_path)
        self.classifier = CharClassifier(classifier_path)

    def read_plate(self, plate_bgr):
        """Segmentation + classification d'une plaque déjà recadrée."""
        t0 = time.perf_counter()
        seg = segment_characters(plate_bgr)
        t1 = time.perf_counter()
        text = self.classifier.predict(seg.chars)
        t2 = time.perf_counter()
        return seg, text, {"segmentation": (t1 - t0) * 1000, "classification": (t2 - t1) * 1000}

    def __call__(self, img_bgr, max_plates: int = 5):
        t0 = time.perf_counter()
        boxes = self.detector.detect(img_bgr)[:max_plates]
        t_det = (time.perf_counter() - t0) * 1000
        results = []
        for b in boxes:
            seg, text, tm = self.read_plate(PlateDetector.crop(img_bgr, b))
            tm["detection"] = t_det
            results.append(PlateResult(box=tuple(b[:4]), det_score=b[4], text=text,
                                       char_boxes=seg.boxes, seg_config=seg.config, timings_ms=tm))
        return results


def draw(img_bgr, results):
    out = img_bgr.copy()
    th = max(2, out.shape[1] // 300)
    for r in results:
        x1, y1, x2, y2 = map(int, r.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), th)
        label = f"{r.text or '?'} ({r.det_score:.2f})"
        fs = max(0.6, out.shape[1] / 900)
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        y_txt = max(tht + 6, y1 - 6)
        cv2.rectangle(out, (x1, y_txt - tht - 6), (x1 + tw + 6, y_txt + 4), (0, 200, 0), -1)
        cv2.putText(out, label, (x1 + 3, y_txt), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th)
    return out


def main():
    ap = argparse.ArgumentParser(description="Lecture de plaques d'immatriculation")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", help="image annotée (une seule image en entrée)")
    args = ap.parse_args()
    rec = PlateRecognizer()
    for p in args.images:
        img = cv2.imread(p)
        if img is None:
            print(f"{p} : image illisible")
            continue
        res = rec(img)
        if not res:
            print(f"{p} : aucune plaque détectée")
        for r in res:
            t = r.timings_ms
            print(f"{p} : {r.text or '(aucun caractère)'}  [détection {r.det_score:.2f}, "
                  f"{t['detection']:.0f} + {t['segmentation']:.0f} + {t['classification']:.0f} ms]")
        if args.out and len(args.images) == 1:
            cv2.imwrite(args.out, draw(img, res))
            print("image annotée :", args.out)


if __name__ == "__main__":
    main()
