"""Phase 2a : détection des plaques avec YOLOv8-nano sur CPU."""
import numpy as np

from .config import CROP_PAD, DET_CONF, DETECTOR_PATH, IMG_SIZE
from .preprocessing import resize_320


class PlateDetector:
    def __init__(self, weights=DETECTOR_PATH, conf: float = DET_CONF):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf = conf

    def detect(self, img_bgr: np.ndarray, conf: float | None = None):
        """Retourne une liste de (x1, y1, x2, y2, score) dans les coordonnées
        de l'image d'origine, triée par score décroissant."""
        img320, (sx, sy) = resize_320(img_bgr, IMG_SIZE)          # phase 1
        res = self.model.predict(img320, imgsz=IMG_SIZE, conf=self.conf if conf is None else conf,
                                 device="cpu", verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            out.append((x1 * sx, y1 * sy, x2 * sx, y2 * sy, float(s)))
        return sorted(out, key=lambda b: -b[4])

    @staticmethod
    def crop(img_bgr: np.ndarray, box, pad: float = CROP_PAD) -> np.ndarray:
        """Découpe la plaque dans l'image d'origine (pleine résolution), avec
        une petite marge pour ne pas couper les caractères du bord."""
        H, W = img_bgr.shape[:2]
        x1, y1, x2, y2 = box[:4]
        px, py = pad * (x2 - x1), pad * (y2 - y1)
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))
        return img_bgr[y1:y2, x1:x2]
