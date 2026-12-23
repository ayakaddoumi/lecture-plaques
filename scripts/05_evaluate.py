"""Évaluation sur le jeu de test (images jamais vues, doublons exclus).

1. Détection : mAP Ultralytics + rappel à IoU >= 0,5 sur les images d'origine.
2. Lecture seule (OCR) sur les boîtes annotées : isole segmentation + classifieur.
3. Pipeline complet (détection -> segmentation -> classification).
4. Comparaison des 6 classifieurs sur les vrais caractères des plaques.
5. Temps de calcul par étape (CPU).

Les plaques sont lues par rapport à data/plaques_verite_terrain.csv (annotée
à la main) ; seules les plaques « lisibles » comptent pour la lecture.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (CHARS_DIR, CLASSES, DETECTOR_PATH, FIGURES_DIR, IMG_SIZE, LABELS_CSV,  # noqa: E402
                        OUTPUTS_DIR, RAW_DIR, SPLITS_CSV, YOLO_DIR)
from src.detection import PlateDetector  # noqa: E402
from src.features import extract  # noqa: E402
from src.pipeline import PlateRecognizer, draw  # noqa: E402
from src.segmentation import segment_characters  # noqa: E402


def levenshtein(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def lenient(s: str) -> str:
    """Lecture tolérante : O/0 et I/1 sont souvent dessinés à l'identique."""
    return s.replace("O", "0").replace("I", "1")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def text_metrics(df, col):
    gt, pr = df["texte"].tolist(), df[col].fillna("").tolist()
    n_chars = sum(len(g) for g in gt)
    return {
        "plaques": len(df),
        "lecture_exacte": round(float(np.mean([g == p for g, p in zip(gt, pr)])), 3),
        "lecture_exacte_tolerante_O0_I1": round(float(np.mean(
            [lenient(g) == lenient(p) for g, p in zip(gt, pr)])), 3),
        "CER": round(sum(levenshtein(g, p) for g, p in zip(gt, pr)) / n_chars, 3),
        "precision_caracteres_1_moins_CER": round(1 - sum(levenshtein(g, p) for g, p in zip(gt, pr)) / n_chars, 3),
    }


def main():
    from ultralytics import YOLO

    OUTPUTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {}

    # ---------------- 1. détection -------------------------------------------
    val = YOLO(str(DETECTOR_PATH)).val(data=str(YOLO_DIR / "data.yaml"), split="test", imgsz=IMG_SIZE,
                                        device="cpu", plots=False, verbose=False,
                                        project=str(OUTPUTS_DIR / "runs"), name="test", exist_ok=True)
    metrics["detection_ultralytics_test"] = {
        "precision": round(float(val.box.mp), 3), "rappel": round(float(val.box.mr), 3),
        "mAP50": round(float(val.box.map50), 3), "mAP50-95": round(float(val.box.map), 3)}

    splits = pd.read_csv(SPLITS_CSV)
    test = splits[splits.split == "test"]
    gt = pd.read_csv(LABELS_CSV, keep_default_na=False)
    rec = PlateRecognizer()

    rows, n_imgs, det_times, seg_times, cls_times = [], 0, [], [], []
    gallery = []
    for _, r in test.iterrows():
        img = cv2.imread(str(RAW_DIR / "images" / r.image))
        n_imgs += 1
        t0 = time.perf_counter()
        results = rec(img)
        det_times.append(results[0].timings_ms["detection"] if results else (time.perf_counter() - t0) * 1000)
        for p in results:
            seg_times.append(p.timings_ms["segmentation"])
            cls_times.append(p.timings_ms["classification"])
        used = set()
        for k, b in enumerate(r.boites.split(";")):
            box = tuple(map(float, b.split(",")))
            g = gt[(gt.image == r.image) & (gt.plaque == k)].iloc[0]
            # lecture seule : sur la boîte annotée
            seg_gt, txt_gt, _ = rec.read_plate(PlateDetector.crop(img, box))
            # pipeline complet : détection associée (meilleur IoU)
            best, best_iou = None, 0.0
            for j, p in enumerate(results):
                v = iou(box, p.box)
                if j not in used and v > best_iou:
                    best, best_iou = j, v
            hit = best is not None and best_iou >= 0.5
            if hit:
                used.add(best)
            rows.append({"image": r.image, "plaque": k, "statut": g.statut, "texte": g.texte,
                         "iou_detection": round(best_iou, 3), "detectee": hit,
                         "score_detection": round(results[best].det_score, 3) if hit else None,
                         "lu_sur_boite_annotee": txt_gt, "n_car_segmentes": len(seg_gt.chars),
                         "lu_pipeline_complet": results[best].text if hit else "",
                         "_chars": seg_gt.chars})
        n_fp = len(results) - len(used)
        rows[-1]["faux_positifs_image"] = n_fp
        if len(gallery) < 12 and any(row["statut"] == "lisible" for row in rows[-len(r.boites.split(';')):]):
            gallery.append((r.image, draw(img, results)))

    df = pd.DataFrame(rows)
    plates = df[df.statut != "non_plaque"]
    metrics["detection_iou50_images_originales"] = {
        "plaques_annotees": int(len(plates)),
        "rappel": round(float(plates.detectee.mean()), 3),
        "rappel_plaques_lisibles": round(float(df[df.statut == "lisible"].detectee.mean()), 3),
        "faux_positifs_total": int(df.faux_positifs_image.fillna(0).sum()),
    }

    readable = df[df.statut == "lisible"].copy()
    metrics["lecture_sur_boites_annotees"] = text_metrics(readable, "lu_sur_boite_annotee")
    metrics["pipeline_complet"] = text_metrics(readable, "lu_pipeline_complet")
    seg_ok = readable.n_car_segmentes == readable.texte.str.len()
    metrics["segmentation_bon_nombre_de_caracteres"] = round(float(seg_ok.mean()), 3)

    # ---------------- 4. classifieurs sur les vrais caractères ---------------
    real_X, real_y = [], []
    for _, row in readable[seg_ok].iterrows():
        for c, ch in zip(row["_chars"], row["texte"]):
            real_X.append(c)
            real_y.append(CLASSES.index(ch))
    real_X, real_y = np.asarray(real_X), np.asarray(real_y)
    comp = pd.read_csv(OUTPUTS_DIR / "classifieur_comparaison.csv")
    d = np.load(CHARS_DIR / "chars.npz")
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    accs = []
    for _, c in comp.iterrows():
        params = json.loads(c.params)
        est = (KNeighborsClassifier(weights="distance", n_jobs=-1, **params) if c.modele == "K-NN"
               else SVC(kernel="rbf", gamma="scale", **params))
        est.fit(extract(d["X"], c.descripteur), d["y"])
        pred = est.predict(extract(real_X, c.descripteur))
        accs.append(round(float((pred == real_y).mean()), 3))
    comp["acc_vrais_caracteres_test"] = accs
    comp.to_csv(OUTPUTS_DIR / "classifieur_comparaison.csv", index=False)
    metrics["classifieurs_sur_vrais_caracteres"] = {
        "n_caracteres": int(len(real_y)),
        "resultats": comp[["modele", "descripteur", "acc_test_polices_inconnues",
                           "acc_vrais_caracteres_test"]].to_dict("records")}

    # ---------------- 5. temps -----------------------------------------------
    metrics["temps_cpu_ms"] = {
        "detection_par_image": round(float(np.median(det_times)), 1),
        "segmentation_par_plaque": round(float(np.median(seg_times)), 1),
        "classification_par_plaque": round(float(np.median(cls_times)), 1),
    }

    df.drop(columns=["_chars"]).to_csv(OUTPUTS_DIR / "resultats_test.csv", index=False)
    (OUTPUTS_DIR / "metriques_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    # galerie de résultats
    tiles = []
    for name, im in gallery:
        h = 300
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        im = cv2.resize(im, (450, h)) if im.shape[1] > 450 else cv2.copyMakeBorder(
            im, 0, 0, 0, 450 - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        tiles.append(im)
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(FIGURES_DIR / "galerie_test.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
