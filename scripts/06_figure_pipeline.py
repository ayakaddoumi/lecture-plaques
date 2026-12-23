"""Figure « pas à pas » du pipeline sur une image (pour le rapport / la soutenance).

Usage : python scripts/06_figure_pipeline.py [chemin/image.png]
Sortie : outputs/figures/pipeline_<image>.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import FIGURES_DIR, IMG_SIZE, RAW_DIR  # noqa: E402
from src.detection import PlateDetector  # noqa: E402
from src.pipeline import PlateRecognizer  # noqa: E402
from src.preprocessing import resize_320  # noqa: E402
from src.segmentation import segment_characters  # noqa: E402


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_DIR / "images" / "Cars118.png"
    img = cv2.imread(str(path))
    rec = PlateRecognizer()
    img320, (sx, sy) = resize_320(img, IMG_SIZE)
    boxes = rec.detector.detect(img)
    if not boxes:
        sys.exit("aucune plaque détectée")
    b = boxes[0]
    det = img320.copy()
    cv2.rectangle(det, (int(b[0] / sx), int(b[1] / sy)), (int(b[2] / sx), int(b[3] / sy)), (0, 220, 0), 2)
    plate = PlateDetector.crop(img, b)
    seg = segment_characters(plate)
    text = rec.classifier.predict(seg.chars)
    boxed = cv2.cvtColor(seg.gray, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in seg.boxes:
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 0, 255), 2)

    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)  # noqa: E731
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(4, max(6, len(seg.chars)))
    panels = [
        (gs[0:2, 0:2], rgb(img), "Image d'origine"),
        (gs[0:2, 2:4], rgb(det), f"Phase 1+2 : 320x320 + YOLOv8n (score {b[4]:.2f})"),
        (gs[0, 4:], rgb(plate), "Plaque recadrée (pleine résolution)"),
        (gs[1, 4:], seg.binary, f"Binarisation ({seg.config})"),
        (gs[2, 0:3], seg.cleaned, "Phase 1 : ouverture + fermeture"),
        (gs[2, 3:], rgb(boxed), f"Phase 2 : contours retenus ({len(seg.boxes)})"),
    ]
    for spec, im, title in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for i, (c, ch) in enumerate(zip(seg.chars, text)):
        ax = fig.add_subplot(gs[3, i])
        ax.imshow(c, cmap="gray")
        ax.set_title(ch, fontsize=14, color="darkgreen")
        ax.axis("off")
    fig.suptitle(f"Phases 3+4 : {rec.classifier.name} → « {text} »", fontsize=14)
    fig.tight_layout()
    out = FIGURES_DIR / f"pipeline_{path.stem}.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(text, "->", out)


if __name__ == "__main__":
    main()
