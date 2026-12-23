"""Phase 3 : entraînement du classifieur de caractères (K-NN et SVM, Scikit-Learn).

Protocole :
- les polices sont réparties en polices d'entraînement et polices de test :
  le test mesure donc la capacité à lire une police jamais vue ;
- les hyperparamètres sont choisis par validation croisée groupée par police
  (GroupKFold) sur les polices d'entraînement ;
- 6 modèles comparés : {K-NN, SVM} x {pixels, HOG, HOG+pixels} ;
- le meilleur est réentraîné sur toutes les polices et sauvegardé.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CHARS_DIR, CLASSES, CLASSIFIER_PATH, KNN_PATH, FIGURES_DIR, MODELS_DIR, OUTPUTS_DIR, SEED  # noqa: E402
from src.features import extract  # noqa: E402

MODELS = {
    "K-NN": (KNeighborsClassifier(weights="distance", n_jobs=-1),
             {"n_neighbors": [1, 3, 5, 9]}),
    "SVM": (SVC(kernel="rbf", gamma="scale", random_state=SEED),
            {"C": [3, 10]}),
}
FEATURES = ["pixels", "hog", "hog+pixels"]


def main():
    d = np.load(CHARS_DIR / "chars.npz")
    X_img, y, font, fonts = d["X"], d["y"], d["font"], d["fonts"]
    rng = np.random.default_rng(SEED)
    test_fonts = rng.choice(len(fonts), size=max(1, len(fonts) // 5), replace=False)
    is_test = np.isin(font, test_fonts)
    print("polices de test :", ", ".join(fonts[test_fonts]))
    print(f"train : {(~is_test).sum()} caractères, test : {is_test.sum()} caractères")

    rows, best, best_knn = [], None, None
    for feat in FEATURES:
        F = extract(X_img, feat)
        for name, (est, grid) in MODELS.items():
            t0 = time.time()
            gs = GridSearchCV(est, grid, cv=GroupKFold(n_splits=3), n_jobs=-1)
            gs.fit(F[~is_test], y[~is_test], groups=font[~is_test])
            t_fit = time.time() - t0
            t0 = time.time()
            pred = gs.predict(F[is_test])
            t_pred = (time.time() - t0) / is_test.sum() * 1000
            acc = accuracy_score(y[is_test], pred)
            rows.append({"modele": name, "descripteur": feat, "dim": F.shape[1],
                         "params": json.dumps(gs.best_params_), "acc_validation": round(gs.best_score_, 4),
                         "acc_test_polices_inconnues": round(acc, 4),
                         "temps_entrainement_s": round(t_fit, 1), "ms_par_caractere": round(t_pred, 3)})
            print(rows[-1])
            if best is None or gs.best_score_ > best[0]:
                best = (gs.best_score_, name, feat, gs.best_params_, pred)
            if name == "K-NN" and (best_knn is None or gs.best_score_ > best_knn[0]):
                best_knn = (gs.best_score_, name, feat, gs.best_params_)

    res = pd.DataFrame(rows)
    res.to_csv(OUTPUTS_DIR / "classifieur_comparaison.csv", index=False)
    print(res.to_string(index=False))

    # matrice de confusion du modèle choisi (sur la validation croisée) évalué sur les polices de test
    _, name, feat, params, pred = best
    cm = confusion_matrix(y[is_test], pred, labels=range(len(CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(13, 12))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", include_values=False,
                                                             colorbar=True)
    ax.set_title(f"{name} + {feat} : matrice de confusion (polices jamais vues, normalisée par ligne)")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "matrice_confusion_caracteres.png", dpi=110)

    # confusions les plus fréquentes
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:10], off.shape))[0]
    conf = [(CLASSES[i], CLASSES[j], round(float(off[i, j]), 3)) for i, j in top]
    print("confusions principales (vrai -> prédit, taux) :", conf)

    # modèle final : réentraîné sur toutes les polices
    est = MODELS[name][0].set_params(**params)
    if name == "SVM":
        # calibration de Platt : donne une probabilité par classe (affichée dans
        # l'application) sans changer la classe prédite par predict()
        est.set_params(probability=True)
    est.fit(extract(X_img, feat), y)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": est, "features": feat, "classes": CLASSES, "name": name, "params": params},
                CLASSIFIER_PATH, compress=3)
    (OUTPUTS_DIR / "classifieur_choisi.json").write_text(json.dumps(
        {"modele": name, "descripteur": feat, "params": params,
         "confusions_principales": conf}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"modèle retenu : {name} + {feat} {params} -> {CLASSIFIER_PATH}")

    # meilleur K-NN, sauvegardé aussi pour pouvoir comparer les deux dans l'application
    _, kname, kfeat, kparams = best_knn
    knn = MODELS["K-NN"][0].set_params(**kparams)
    knn.fit(extract(X_img, kfeat), y)
    joblib.dump({"model": knn, "features": kfeat, "classes": CLASSES, "name": kname, "params": kparams},
                KNN_PATH, compress=3)
    print(f"meilleur K-NN : {kfeat} {kparams} -> {KNN_PATH}")


if __name__ == "__main__":
    main()
