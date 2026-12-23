"""Génère le jeu de caractères d'entraînement (phase 3, données).

Sortie : data/chars/chars.npz avec X (N, 28, 28), y (classe), font (indice
de police) et la liste des polices. Une planche d'exemples est enregistrée
dans outputs/figures/caracteres_synthetiques.png.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CHARS_DIR, CLASSES, FIGURES_DIR, SEED  # noqa: E402
from src.synth_chars import available_fonts, generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-font", type=int, default=16, help="variantes par caractère et par police")
    args = ap.parse_args()

    fonts = available_fonts()
    print(f"{len(fonts)} polices trouvées :", ", ".join(p.name for p in fonts))
    X, y, f = generate(fonts, args.per_font, SEED)
    CHARS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CHARS_DIR / "chars.npz", X=X, y=y, font=f,
                        fonts=np.array([p.name for p in fonts]))
    print(f"{len(X)} caractères -> {CHARS_DIR / 'chars.npz'}")

    # planche : une ligne par classe, 16 exemples tirés au hasard
    rng = np.random.default_rng(0)
    rows = []
    for ci in range(len(CLASSES)):
        idx = rng.choice(np.nonzero(y == ci)[0], 16, replace=False)
        rows.append(np.hstack([np.pad(X[i], 1, constant_values=90) for i in idx]))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sheet = np.vstack(rows)
    cv2.imwrite(str(FIGURES_DIR / "caracteres_synthetiques.png"),
                cv2.resize(sheet, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
