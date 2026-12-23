"""Historique des analyses (SQLite, bibliothèque standard).

Chaque analyse garde l'image envoyée, l'image annotée, le texte lu et,
si l'utilisateur la donne, la lecture corrigée. Ces corrections forment un
jeu de plaques réelles étiquetées, réutilisable pour améliorer le modèle.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from src.config import ROOT

APP_DATA = ROOT / "data" / "app"
DB_PATH = APP_DATA / "historique.db"
IMAGES_DIR = APP_DATA / "images"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date            TEXT NOT NULL,
    nom_fichier     TEXT,
    source          TEXT,              -- envoi, webcam, exemple
    classifieur     TEXT,
    texte_lu        TEXT,              -- plaques lues, séparées par « | »
    nb_plaques      INTEGER,
    score_detection REAL,
    temps_total_ms  REAL,
    texte_corrige   TEXT,              -- NULL = pas encore vérifié
    statut          TEXT DEFAULT 'a_verifier',  -- a_verifier, correct, corrige
    details         TEXT               -- JSON : temps par phase, scores...
);
"""


def init():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as c:
        c.executescript(SCHEMA)


@contextmanager
def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def add(result: dict, filename: str, source: str, original_jpg: bytes, annotated_jpg: bytes) -> int:
    plates = result["plaques"]
    with connect() as c:
        cur = c.execute(
            "INSERT INTO analyses (date, nom_fichier, source, classifieur, texte_lu, nb_plaques,"
            " score_detection, temps_total_ms, details) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), filename, source, result["classifieur"],
             " | ".join(p["texte"] or "?" for p in plates), len(plates),
             max((p["score_detection"] for p in plates), default=None), result["temps_ms"]["total"],
             json.dumps({"temps_ms": result["temps_ms"],
                         "plaques": [{k: p[k] for k in ("texte", "score_detection", "boite", "binarisation")}
                                     for p in plates]}, ensure_ascii=False)))
        aid = cur.lastrowid
    (IMAGES_DIR / f"{aid}_original.jpg").write_bytes(original_jpg)
    (IMAGES_DIR / f"{aid}_annotee.jpg").write_bytes(annotated_jpg)
    return aid


def _row(r) -> dict:
    d = dict(r)
    d["details"] = json.loads(d["details"]) if d["details"] else {}
    d["image_url"] = f"/api/historique/{d['id']}/image?type=annotee"
    return d


def list_all(limit: int = 200) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_row(r) for r in rows]


def get(aid: int) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM analyses WHERE id = ?", (aid,)).fetchone()
    return _row(r) if r else None


def set_feedback(aid: int, correct: bool, corrected_text: str | None) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT texte_lu FROM analyses WHERE id = ?", (aid,)).fetchone()
        if r is None:
            return None
        if correct:
            c.execute("UPDATE analyses SET statut='correct', texte_corrige=? WHERE id=?", (r["texte_lu"], aid))
        else:
            c.execute("UPDATE analyses SET statut='corrige', texte_corrige=? WHERE id=?", (corrected_text, aid))
    return get(aid)


def delete(aid: int) -> bool:
    with connect() as c:
        n = c.execute("DELETE FROM analyses WHERE id = ?", (aid,)).rowcount
    for kind in ("original", "annotee"):
        p = IMAGES_DIR / f"{aid}_{kind}.jpg"
        if p.exists():
            p.unlink()
    return n > 0


def image_path(aid: int, kind: str) -> Path:
    return IMAGES_DIR / f"{aid}_{'original' if kind == 'original' else 'annotee'}.jpg"


def stats() -> dict:
    with connect() as c:
        r = c.execute(
            "SELECT COUNT(*) n, SUM(statut='correct') ok, SUM(statut='corrige') ko,"
            " AVG(temps_total_ms) t FROM analyses").fetchone()
    n, ok, ko = r["n"] or 0, r["ok"] or 0, r["ko"] or 0
    return {"analyses": n, "verifiees": ok + ko, "correctes": ok, "corrigees": ko,
            "taux_lecture_correcte": round(ok / (ok + ko), 3) if ok + ko else None,
            "temps_moyen_ms": round(r["t"], 1) if r["t"] else None}
