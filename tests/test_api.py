"""Tests de l'API (pytest). Lancement : .venv\\Scripts\\python -m pytest -q

Les tests utilisent une base SQLite temporaire : l'historique réel n'est pas modifié.
"""
import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app
from src.config import ROOT

EXEMPLE = "Cars118.png"   # plaque « JA62UAR », lue correctement


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    db.DB_PATH = tmp / "test.db"
    db.IMAGES_DIR = tmp / "images"
    with TestClient(app) as c:   # déclenche le chargement des modèles
        yield c


def test_sante(client):
    r = client.get("/api/sante")
    assert r.status_code == 200
    assert r.json()["statut"] == "ok"
    assert {"svm", "knn"} <= set(r.json()["classifieurs"])


def test_interface_servie(client):
    r = client.get("/")
    assert r.status_code == 200 and "LecturePlaque" in r.text


@pytest.mark.parametrize("clf", ["svm", "knn"])
def test_exemple_lu(client, clf):
    r = client.post(f"/api/exemples/{EXEMPLE}/reconnaitre", params={"classifieur": clf})
    assert r.status_code == 200
    res = r.json()
    assert res["plaques"], "une plaque doit être détectée"
    assert res["plaques"][0]["texte"] == "JA62UAR"
    car = res["plaques"][0]["caracteres"][0]
    assert abs(sum(a["score"] for a in car["alternatives"]) - 1) < 0.2
    assert set(res["temps_ms"]) == {"pretraitement", "detection", "segmentation", "classification", "total"}


def test_envoi_fichier(client):
    with open(ROOT / "app" / "exemples" / "Cars177.png", "rb") as f:
        r = client.post("/api/reconnaitre", files={"image": ("voiture.png", f, "image/png")},
                        data={"classifieur": "svm", "seuil": "0.25"})
    assert r.status_code == 200
    assert r.json()["plaques"][0]["texte"] == "GOOD"
    assert r.json()["id"] is not None


def test_fichier_invalide(client):
    r = client.post("/api/reconnaitre", files={"image": ("note.txt", b"pas une image", "text/plain")})
    assert r.status_code == 400


def test_parametres_invalides(client):
    assert client.post(f"/api/exemples/{EXEMPLE}/reconnaitre", params={"seuil": 2}).status_code == 422
    assert client.post(f"/api/exemples/{EXEMPLE}/reconnaitre", params={"classifieur": "cnn"}).status_code == 422
    assert client.post("/api/exemples/inconnu.png/reconnaitre").status_code == 404


def test_historique_verification_suppression(client):
    aid = client.post(f"/api/exemples/{EXEMPLE}/reconnaitre").json()["id"]
    r = client.put(f"/api/historique/{aid}/verification", json={"correct": False, "texte": "ja62 uar"})
    assert r.status_code == 200 and r.json()["texte_corrige"] == "JA62UAR" and r.json()["statut"] == "corrige"
    assert client.put(f"/api/historique/{aid}/verification", json={"correct": False}).status_code == 422
    assert client.get(f"/api/historique/{aid}/image").status_code == 200
    stats = client.get("/api/historique").json()["stats"]
    assert stats["corrigees"] >= 1
    csv_text = client.get("/api/historique/export.csv").text
    assert "texte_corrige" in csv_text
    assert client.delete(f"/api/historique/{aid}").status_code == 200
    assert client.delete(f"/api/historique/{aid}").status_code == 404


def test_performances(client):
    r = client.get("/api/performances")
    assert r.status_code == 200
    m = r.json()["metriques"]
    assert 0 < m["pipeline_complet"]["lecture_exacte"] <= 1
    assert len(r.json()["classifieurs"]) == 6
