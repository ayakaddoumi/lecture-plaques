"""Prépare le dataset Kaggle « Car License Plate Detection » pour YOLOv8.

1. lit les annotations Pascal VOC (data/raw/annotations/*.xml) ;
2. regroupe les images quasi identiques (hash perceptuel) pour qu'un même
   véhicule ne se retrouve pas à la fois en entraînement et en test ;
3. découpe en train / val / test (70 / 15 / 15) par groupe ;
4. écrit les images redimensionnées en 320x320 (phase 1) et les étiquettes
   YOLO (classe 0 = plaque) dans data/yolo/.
"""
import csv
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMG_SIZE, RAW_DIR, SEED, SPLIT_RATIOS, SPLITS_CSV, YOLO_DIR  # noqa: E402
from src.preprocessing import resize_320  # noqa: E402


def read_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 > 1 and y2 - y1 > 1:
            boxes.append((x1, y1, x2, y2))
    return root.find("filename").text, w, h, boxes


def dhash(img: np.ndarray, size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def group_duplicates(hashes: list[int], max_dist: int = 6) -> list[int]:
    """Union-find : deux images dont les hash diffèrent de <= max_dist bits
    appartiennent au même groupe."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if bin(hashes[i] ^ hashes[j]).count("1") <= max_dist:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(hashes))]


def main():
    xmls = sorted((RAW_DIR / "annotations").glob("*.xml"))
    items, hashes = [], []
    for x in xmls:
        fname, w, h, boxes = read_voc(x)
        img = cv2.imread(str(RAW_DIR / "images" / fname))
        if img is None or not boxes:
            print("ignorée :", fname)
            continue
        items.append((fname, w, h, boxes))
        hashes.append(dhash(img))

    groups = group_duplicates(hashes)
    uniq = sorted(set(groups))
    n_dup = len(items) - len(uniq)
    print(f"{len(items)} images, {len(uniq)} groupes ({n_dup} quasi-doublons regroupés)")

    rng = random.Random(SEED)
    rng.shuffle(uniq)
    n_tr = int(round(SPLIT_RATIOS[0] * len(uniq)))
    n_va = int(round(SPLIT_RATIOS[1] * len(uniq)))
    split_of_group = {g: "train" for g in uniq[:n_tr]}
    split_of_group.update({g: "val" for g in uniq[n_tr:n_tr + n_va]})
    split_of_group.update({g: "test" for g in uniq[n_tr + n_va:]})

    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for s in ("train", "val", "test"):
        (YOLO_DIR / "images" / s).mkdir(parents=True)
        (YOLO_DIR / "labels" / s).mkdir(parents=True)

    rows, counts = [], {"train": 0, "val": 0, "test": 0}
    for (fname, w, h, boxes), g in zip(items, groups):
        split = split_of_group[g]
        counts[split] += 1
        img = cv2.imread(str(RAW_DIR / "images" / fname))
        img320, _ = resize_320(img, IMG_SIZE)
        stem = Path(fname).stem
        cv2.imwrite(str(YOLO_DIR / "images" / split / f"{stem}.jpg"), img320,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        # les coordonnées normalisées ne changent pas avec un redimensionnement
        lines = []
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (YOLO_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        rows.append({"image": fname, "split": split, "groupe": g, "n_plaques": len(boxes),
                     "boites": ";".join(",".join(str(int(v)) for v in b) for b in boxes)})

    with open(SPLITS_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    yaml = (f"path: {YOLO_DIR.as_posix()}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: plaque\n")
    (YOLO_DIR / "data.yaml").write_text(yaml)
    print("répartition :", counts)


if __name__ == "__main__":
    main()
