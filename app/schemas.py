"""Schémas Pydantic : valident les entrées et documentent les réponses de
l'API (visibles dans la documentation interactive /docs)."""
from pydantic import BaseModel, Field


class Alternative(BaseModel):
    label: str = Field(description="Caractère candidat")
    score: float = Field(description="Score relatif (somme = 1 sur toutes les classes)")


class Caractere(BaseModel):
    label: str = Field(description="Caractère retenu")
    alternatives: list[Alternative] = Field(description="Les 3 meilleurs candidats")
    image: str = Field(description="Caractère normalisé 28x28 (data URL PNG)")


class Etapes(BaseModel):
    plaque: str = Field(description="Plaque recadrée en pleine résolution")
    gris: str = Field(description="Niveaux de gris + CLAHE (+ redressement)")
    binaire: str = Field(description="Binarisation retenue")
    nettoyee: str = Field(description="Après ouverture / fermeture")
    contours: str = Field(description="Contours retenus comme caractères")


class Plaque(BaseModel):
    texte: str
    score_detection: float
    boite: list[int] = Field(description="x1, y1, x2, y2 dans l'image envoyée")
    binarisation: str
    etapes: Etapes
    caracteres: list[Caractere]


class Temps(BaseModel):
    pretraitement: float
    detection: float
    segmentation: float
    classification: float
    total: float


class Analyse(BaseModel):
    id: int | None = Field(None, description="Identifiant dans l'historique")
    classifieur: str
    seuil_detection: float
    taille_image: list[int]
    image_annotee: str
    image_320: str
    plaques: list[Plaque]
    temps_ms: Temps


class Verification(BaseModel):
    correct: bool = Field(description="True si la lecture est juste")
    texte: str | None = Field(None, max_length=40, description="Lecture corrigée si correct = False")


class Sante(BaseModel):
    statut: str
    detecteur: str
    classifieurs: dict[str, str]


class Exemple(BaseModel):
    nom: str
    url: str
    note: str
