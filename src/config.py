"""Paramètres communs à tout le projet (chemins, tailles, graines)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Données -----------------------------------------------------------------
RAW_DIR = ROOT / "data" / "raw"            # dataset Kaggle décompressé (images/ + annotations/)
YOLO_DIR = ROOT / "data" / "yolo"          # dataset converti au format YOLO, images en 320x320
CHARS_DIR = ROOT / "data" / "chars"        # caractères synthétiques (npz)
SPLITS_CSV = ROOT / "data" / "splits.csv"  # image -> train / val / test
LABELS_CSV = ROOT / "data" / "plaques_verite_terrain.csv"  # texte des plaques (annoté à la main)

MODELS_DIR = ROOT / "models"
DETECTOR_PATH = MODELS_DIR / "plate_yolov8n.pt"
CLASSIFIER_PATH = MODELS_DIR / "char_classifier.joblib"   # meilleur modèle (SVM)
KNN_PATH = MODELS_DIR / "char_knn.joblib"                # meilleur K-NN, pour comparaison

OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test

# --- Phase 1 : prétraitement ---------------------------------------------------
IMG_SIZE = 320          # taille d'entrée imposée par le cahier des charges
PLATE_HEIGHT = 100      # hauteur à laquelle chaque plaque recadrée est normalisée
MORPH_KERNEL = (3, 3)   # noyau des ouvertures / fermetures

# --- Phase 2 : détection --------------------------------------------------------
DET_CONF = 0.25         # seuil de confiance YOLO
CROP_PAD = 0.04         # marge ajoutée autour de la boîte détectée (fraction)

# --- Phase 3 : caractères -------------------------------------------------------
CHAR_SIZE = 28          # chaque caractère segmenté est normalisé en 28x28
CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Polices Windows utilisées pour fabriquer les caractères d'entraînement :
# des sans-serif et des polices « techniques » proches des plaques réelles.
FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts"), Path("/Library/Fonts")]
FONT_FILES = [
    "arial.ttf", "arialbd.ttf", "ARIALN.TTF", "ARIALNB.TTF", "ariblk.ttf",
    "bahnschrift.ttf", "calibri.ttf", "calibrib.ttf", "consola.ttf", "consolab.ttf",
    "cour.ttf", "courbd.ttf", "verdana.ttf", "verdanab.ttf", "tahoma.ttf",
    "tahomabd.ttf", "trebuc.ttf", "trebucbd.ttf", "segoeui.ttf", "segoeuib.ttf",
    "seguisb.ttf", "impact.ttf", "lucon.ttf", "micross.ttf", "OCRAEXT.TTF",
    "GOTHIC.TTF", "GOTHICB.TTF", "FRADM.TTF", "FRADMCN.TTF", "FRAMDCN.TTF",
    "AGENCYR.TTF", "AGENCYB.TTF", "corbel.ttf", "corbelb.ttf", "Candara.ttf",
    "Candarab.ttf", "LSANS.TTF", "ERASMD.TTF", "GIL_____.TTF", "TCM_____.TTF",
    "CascadiaMono.ttf", "framd.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
    "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
]
