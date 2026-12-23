"""Application web « LecturePlaque » : API FastAPI + interface web.

Lancement :
    .venv\\Scripts\\python -m uvicorn app.main:app --port 8000
puis ouvrir http://localhost:8000 (documentation de l'API : /docs).
"""
import csv
import io
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.config import DET_CONF, FIGURES_DIR, OUTPUTS_DIR

from . import db
from .schemas import Analyse, Exemple, Sante, Verification
from .service import RecognitionService, decode_image

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / "exemples"
MAX_UPLOAD = 10 * 1024 * 1024  # 10 Mo

EXAMPLES = {
    "Cars118.png": "Plaque britannique jaune, nette",
    "Cars177.png": "Plaque lettone, police simple",
    "Cars381.png": "Plaque du Koweït (chiffres)",
    "Cars156.png": "Plaque personnalisée britannique",
    "Cars179.png": "Plaque californienne, légère perspective",
    "Cars37.png": "Plaque de Virginie, décor en fond",
    "Cars322.png": "Plaque inclinée",
    "Cars272.png": "Confusion 1 / I attendue",
    "Cars231.png": "Bande « GB » à gauche, confusion 1 / I",
    "Cars114.png": "Cas difficile : plaque stylisée sur 2 lignes",
    "Cars233.png": "Cas difficile : police à empattements sur fond rouge",
    "Cars79.png": "Cas difficile : fond texturé",
}
FIGURES = {
    "galerie": FIGURES_DIR / "galerie_test.jpg",
    "pipeline": FIGURES_DIR / "pipeline_Cars118.png",
    "confusion": FIGURES_DIR / "matrice_confusion_caracteres.png",
    "caracteres": FIGURES_DIR / "caracteres_synthetiques.png",
    "entrainement_yolo": OUTPUTS_DIR / "runs" / "detecteur" / "results.svg",
    "courbe_pr": OUTPUTS_DIR / "runs" / "detecteur" / "BoxPR_curve.svg",
}

state: dict = {}
lock = threading.Lock()  # une inférence à la fois (CPU)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init()
    state["service"] = RecognitionService()  # modèles chargés une seule fois
    yield
    state.clear()


app = FastAPI(
    title="LecturePlaque : API de reconnaissance de plaques",
    description="Sujet 6 : détection (YOLOv8n) et lecture (contours OpenCV + K-NN / SVM) "
                "de plaques d'immatriculation, sur CPU.",
    version="1.0.0",
    lifespan=lifespan,
)


def _service() -> RecognitionService:
    return state["service"]


def _run(img, filename: str, source: str, classifieur: str, seuil: float) -> dict:
    with lock:
        result, annotated = _service().analyze(img, classifier=classifieur, conf=seuil)
    _, orig = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    _, ann = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    result["id"] = db.add(result, filename, source, orig.tobytes(), ann.tobytes())
    return result


# ------------------------------------------------------------------ API ----

@app.get("/api/sante", response_model=Sante, tags=["système"])
def sante():
    """Vérifie que le serveur et les modèles sont prêts."""
    return {"statut": "ok", **_service().info()}


@app.post("/api/reconnaitre", response_model=Analyse, tags=["reconnaissance"])
def reconnaitre(
    image: UploadFile = File(..., description="Photo JPG / PNG d'un véhicule"),
    classifieur: str = Form("svm", pattern="^(svm|knn)$"),
    seuil: float = Form(DET_CONF, ge=0.05, le=0.95, description="Seuil de confiance de la détection"),
    source: str = Form("envoi", pattern="^(envoi|webcam)$"),
):
    """Détecte et lit les plaques d'une image envoyée. Le résultat contient les
    images intermédiaires de chaque phase et est ajouté à l'historique."""
    data = image.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image trop lourde (10 Mo maximum).")
    img = decode_image(data)
    if img is None:
        raise HTTPException(400, "Fichier illisible : envoyez une image JPG ou PNG.")
    return _run(img, image.filename or "image", source, classifieur, seuil)


@app.get("/api/exemples", response_model=list[Exemple], tags=["reconnaissance"])
def exemples():
    """Images d'exemple (issues du jeu de test, jamais vues à l'entraînement)."""
    return [{"nom": n, "url": f"/api/exemples/{n}", "note": note}
            for n, note in EXAMPLES.items() if (EXAMPLES_DIR / n).exists()]


@app.get("/api/exemples/{nom}", tags=["reconnaissance"], response_class=FileResponse)
def exemple_image(nom: str):
    if nom not in EXAMPLES:
        raise HTTPException(404, "Exemple inconnu.")
    return FileResponse(EXAMPLES_DIR / nom)


@app.post("/api/exemples/{nom}/reconnaitre", response_model=Analyse, tags=["reconnaissance"])
def reconnaitre_exemple(nom: str,
                        classifieur: str = Query("svm", pattern="^(svm|knn)$"),
                        seuil: float = Query(DET_CONF, ge=0.05, le=0.95)):
    """Lance la reconnaissance sur une image d'exemple."""
    if nom not in EXAMPLES:
        raise HTTPException(404, "Exemple inconnu.")
    img = cv2.imread(str(EXAMPLES_DIR / nom))
    return _run(img, nom, "exemple", classifieur, seuil)


@app.get("/api/historique", tags=["historique"])
def historique(limite: int = Query(100, ge=1, le=1000)):
    """Dernières analyses, de la plus récente à la plus ancienne."""
    return {"stats": db.stats(), "analyses": db.list_all(limite)}


@app.get("/api/historique/export.csv", tags=["historique"])
def historique_csv():
    """Export CSV (séparateur « ; », lisible par Excel) : ces lectures vérifiées
    forment un jeu de plaques réelles étiquetées."""
    buf = io.StringIO()
    cols = ["id", "date", "nom_fichier", "source", "classifieur", "texte_lu", "texte_corrige",
            "statut", "nb_plaques", "score_detection", "temps_total_ms"]
    w = csv.writer(buf, delimiter=";")
    w.writerow(cols)
    for r in db.list_all(100000):
        w.writerow([r[c] for c in cols])
    return StreamingResponse(iter(["\ufeff" + buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=historique_plaques.csv"})


@app.get("/api/historique/{aid}/image", tags=["historique"], response_class=FileResponse)
def historique_image(aid: int, type: str = Query("annotee", pattern="^(annotee|original)$")):
    p = db.image_path(aid, type)
    if not p.exists():
        raise HTTPException(404, "Image introuvable.")
    return FileResponse(p)


@app.put("/api/historique/{aid}/verification", tags=["historique"])
def verifier(aid: int, v: Verification):
    """Valide la lecture (correct = true) ou enregistre la lecture corrigée."""
    if not v.correct and not (v.texte or "").strip():
        raise HTTPException(422, "Donnez la lecture corrigée.")
    texte = None if v.correct else "".join(v.texte.upper().split())
    r = db.set_feedback(aid, v.correct, texte)
    if r is None:
        raise HTTPException(404, "Analyse introuvable.")
    return r


@app.delete("/api/historique/{aid}", tags=["historique"])
def supprimer(aid: int):
    if not db.delete(aid):
        raise HTTPException(404, "Analyse introuvable.")
    return {"supprime": aid}


@app.get("/api/performances", tags=["évaluation"])
def performances():
    """Métriques mesurées sur le jeu de test (scripts/05_evaluate.py)."""
    m_path = OUTPUTS_DIR / "metriques_test.json"
    c_path = OUTPUTS_DIR / "classifieur_comparaison.csv"
    if not m_path.exists():
        raise HTTPException(404, "Lancez d'abord scripts/05_evaluate.py.")
    metrics = json.loads(m_path.read_text(encoding="utf-8"))
    comp = []
    if c_path.exists():
        with open(c_path, encoding="utf-8") as f:
            comp = list(csv.DictReader(f))
    return {"metriques": metrics, "classifieurs": comp,
            "figures": {k: f"/api/figures/{k}" for k, p in FIGURES.items() if p.exists()}}


@app.get("/api/figures/{nom}", tags=["évaluation"], response_class=FileResponse)
def figure(nom: str):
    p = FIGURES.get(nom)
    if p is None or not p.exists():
        raise HTTPException(404, "Figure introuvable.")
    return FileResponse(p)


# ------------------------------------------------------------ interface ----
app.mount("/", StaticFiles(directory=APP_DIR / "static", html=True), name="interface")
