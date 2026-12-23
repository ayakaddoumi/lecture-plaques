"""Couche « métier » de l'application : exécute le pipeline et prépare un
résultat détaillé (images intermédiaires de chaque phase, temps, alternatives)
prêt à être affiché par l'interface web."""
import base64
import time

import cv2
import numpy as np

from src.config import CLASSIFIER_PATH, DET_CONF, DETECTOR_PATH, KNN_PATH
from src.detection import PlateDetector
from src.pipeline import CharClassifier, draw, PlateResult
from src.preprocessing import resize_320
from src.segmentation import segment_characters

MAX_SIDE = 1600  # les très grandes photos sont réduites (vitesse)


def to_data_url(img: np.ndarray, ext: str = ".jpg", quality: int = 88) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


class RecognitionService:
    """Charge les modèles une seule fois, au démarrage du serveur."""

    def __init__(self):
        self.detector = PlateDetector(DETECTOR_PATH)
        self.classifiers = {"svm": CharClassifier(CLASSIFIER_PATH)}
        if KNN_PATH.exists():
            self.classifiers["knn"] = CharClassifier(KNN_PATH)
        # premier passage « à blanc » : le premier appel YOLO est toujours plus lent
        self.detector.detect(np.zeros((320, 320, 3), np.uint8))

    def info(self):
        return {"detecteur": "YOLOv8n (plaques), entrée 320x320, CPU",
                "classifieurs": {k: c.name for k, c in self.classifiers.items()}}

    def analyze(self, img: np.ndarray, classifier: str = "svm", conf: float = DET_CONF,
                max_plates: int = 5):
        """Retourne (résultat détaillé, image annotée BGR)."""
        clf = self.classifiers.get(classifier, self.classifiers["svm"])
        t0 = time.perf_counter()
        img320, _ = resize_320(img)                                   # phase 1
        t1 = time.perf_counter()
        boxes = self.detector.detect(img, conf=conf)[:max_plates]     # phase 2a
        t2 = time.perf_counter()

        plates, results = [], []
        t_seg = t_cls = 0.0
        for b in boxes:
            crop = PlateDetector.crop(img, b)
            ts = time.perf_counter()
            seg = segment_characters(crop)                            # phase 2b (+ morpho phase 1)
            tc = time.perf_counter()
            chars = clf.predict_detailed(seg.chars)                   # phases 3-4
            te = time.perf_counter()
            t_seg += tc - ts
            t_cls += te - tc
            text = "".join(c["label"] for c in chars)

            boxed = cv2.cvtColor(seg.gray, cv2.COLOR_GRAY2BGR)
            for (x, y, w, h) in seg.boxes:
                cv2.rectangle(boxed, (x, y), (x + w, y + h), (40, 40, 230), 2)
            for c, im in zip(chars, seg.chars):
                c["image"] = to_data_url(cv2.resize(im, (56, 56), interpolation=cv2.INTER_NEAREST), ".png")
            plates.append({
                "texte": text,
                "score_detection": round(b[4], 3),
                "boite": [int(v) for v in b[:4]],
                "binarisation": seg.config,
                "etapes": {
                    "plaque": to_data_url(crop),
                    "gris": to_data_url(seg.gray),
                    "binaire": to_data_url(seg.binary, ".png"),
                    "nettoyee": to_data_url(seg.cleaned, ".png"),
                    "contours": to_data_url(boxed),
                },
                "caracteres": chars,
            })
            results.append(PlateResult(box=tuple(b[:4]), det_score=b[4], text=text))

        total = (time.perf_counter() - t0) * 1000
        annotated = draw(img, results)
        return {
            "classifieur": clf.name,
            "seuil_detection": conf,
            "taille_image": [int(img.shape[1]), int(img.shape[0])],
            "image_annotee": to_data_url(annotated),
            "image_320": to_data_url(img320),
            "plaques": plates,
            "temps_ms": {
                "pretraitement": round((t1 - t0) * 1000, 1),
                "detection": round((t2 - t1) * 1000, 1),
                "segmentation": round(t_seg * 1000, 1),
                "classification": round(t_cls * 1000, 1),
                "total": round(total, 1),
            },
        }, annotated
