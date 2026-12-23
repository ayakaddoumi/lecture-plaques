"""Phase 2a : entraînement (fine-tuning) de YOLOv8-nano sur CPU pour détecter
les plaques, à partir des poids pré-entraînés COCO.

Usage : python scripts/02_train_detector.py [--epochs 60]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DETECTOR_PATH, IMG_SIZE, MODELS_DIR, OUTPUTS_DIR, SEED, YOLO_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")  # 3,2 M paramètres, téléchargé automatiquement
    model.train(
        data=str(YOLO_DIR / "data.yaml"),
        imgsz=IMG_SIZE,
        epochs=args.epochs,
        batch=args.batch,
        device="cpu",
        workers=4,
        seed=SEED,
        deterministic=True,
        patience=20,
        project=str(OUTPUTS_DIR / "runs"),
        name="detecteur",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    best = OUTPUTS_DIR / "runs" / "detecteur" / "weights" / "best.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy(best, DETECTOR_PATH)
    print("modèle copié dans", DETECTOR_PATH)


if __name__ == "__main__":
    main()
