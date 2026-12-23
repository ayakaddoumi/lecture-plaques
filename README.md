# Sujet 6 : Détection et reconnaissance de plaques d'immatriculation

Pipeline complet de lecture de plaques, **entièrement sur CPU**, conforme au cahier des charges :

| Phase | Cahier des charges | Réalisation |
|---|---|---|
| 1. Prétraitement | Redimensionnement 320x320, ouverture / fermeture | `src/preprocessing.py` : images en 320x320 avant YOLO ; plaque binarisée nettoyée par ouverture (bruit) puis fermeture verticale (traits coupés) |
| 2. Extraction | YOLOv8-nano (CPU) + segmentation par contours OpenCV | `src/detection.py` : YOLOv8n fine-tuné sur CPU ; `src/segmentation.py` : `cv2.findContours` + filtrage géométrique |
| 3. Apprentissage | K-NN ou SVM (Scikit-Learn) sur pixels ou descripteurs | `scripts/04_train_classifier.py` : K-NN **et** SVM, sur pixels, HOG et HOG+pixels (6 modèles comparés) |
| 4. Reconnaissance | Chaîne alphanumérique finale | `src/pipeline.py` : image → texte de la plaque |

![Pipeline pas à pas](outputs/figures/pipeline_Cars118.png)

## Données

- **Car License Plate Detection** (Kaggle, andrewmvd) : 433 images, boîtes au format Pascal VOC, une seule classe.
- **Quasi-doublons** : le dataset contient de nombreuses photos presque identiques du même véhicule. Un hash perceptuel (dHash) les regroupe : **433 images → 297 véhicules distincts**. Le découpage train / val / test (70/15/15 : 313 / 67 / 53 images) se fait **par groupe**. Sans cette précaution, le test contiendrait des images déjà vues à l'entraînement et les scores seraient gonflés.
- **Annotations bruitées** : quelques logos (« SWIFT », « Ciaz », « GRAND i10 ») sont annotés comme des plaques.
- **Pas de texte dans le dataset** : il ne donne que la position des plaques.
  - Pour l'**entraînement** du classifieur, les caractères sont **générés** : 36 classes (0-9, A-Z), 42 polices, 16 variantes dégradées par caractère et par police (rotation, cisaillement, épaisseur du trait, basse résolution, flou, bruit), soit 24 192 caractères. Ils passent par **la même chaîne** que les vrais (binarisation, ouverture / fermeture, normalisation 28x28). Planche : `outputs/figures/caracteres_synthetiques.png`.
  - Pour l'**évaluation**, les 62 plaques du test ont été transcrites à la main (`data/plaques_verite_terrain.csv`) : 41 lisibles, 18 illisibles (floues ou minuscules), 3 logos. La lecture est mesurée sur les 41 plaques lisibles.

## Méthode

**Détection.** YOLOv8n (3,2 M paramètres) pré-entraîné sur COCO, fine-tuné 60 époques en 320x320 sur CPU (Intel i7-1255U, 56 min). Les boîtes prédites sur l'image 320x320 sont ramenées à la résolution d'origine. La plaque est ensuite recadrée **en pleine résolution**, avec une marge de 4 %, pour garder des caractères nets.

**Segmentation.** Étapes :

1. La plaque est mise à 100 px de haut, puis passée en gris avec un contraste local (CLAHE) et un filtre bilatéral.
2. Quatre binarisations sont essayées : Otsu ou adaptative, texte sombre ou clair.
3. Chacune est nettoyée par ouverture puis fermeture.
4. `cv2.findContours` (RETR_CCOMP) ne garde que les contours extérieurs des formes blanches.
5. Filtres sur la hauteur, le rapport largeur/hauteur, le remplissage, et le contact avec le bord (cadre).
6. Les caractères collés sont coupés aux creux de la projection verticale.
7. Les boîtes sont regroupées en lignes (plaques sur 1 ou 2 lignes). On ne garde que celles alignées sur une ligne de tête et une ligne de pied, ajustées par régression robuste (Theil-Sen).
8. La bande « GB / UE » à gauche est supprimée.
9. Une plaque inclinée est redressée automatiquement.

Un score choisit la binarisation la plus plausible : nombre de caractères, régularité des hauteurs, taille relative.

**Classification.** Chaque caractère est normalisé en 28x28, centré, proportions conservées. Les polices sont séparées en 34 polices d'entraînement et 8 polices de test **jamais vues**. Les hyperparamètres sont choisis par validation croisée groupée par police. Le modèle retenu (meilleure validation croisée) est le **SVM RBF (C = 10) sur HOG + pixels**, réentraîné sur toutes les polices.

## Résultats (jeu de test, 53 images jamais vues)

### Détection

| Mesure | Valeur |
|---|---|
| mAP50 / mAP50-95 (Ultralytics, toutes boîtes annotées) | 0,741 / 0,388 |
| Précision / rappel (Ultralytics) | 0,857 / 0,710 |
| Rappel à IoU ≥ 0,5, **plaques lisibles** | **0,927** (38 / 41) |
| Rappel à IoU ≥ 0,5, toutes plaques (lisibles + illisibles) | 0,780 |

Pour comparaison, sur la validation : mAP50 = 0,911, précision 0,918, rappel 0,853. L'écart avec le test vient surtout de deux images qui comptent chacune 4 plaques minuscules et floues, et des logos annotés. Les faux positifs (23 au total) sont surtout des zones de texte, par exemple le slogan « ITS THE LAW » sur une image.

### Classifieurs de caractères

| Modèle | Descripteur | Polices jamais vues | **Vrais caractères des plaques de test** (154) |
|---|---|---|---|
| K-NN (k=5) | pixels 16x16 | 0,937 | 0,870 |
| SVM (C=10) | pixels 16x16 | 0,955 | 0,877 |
| K-NN (k=5) | HOG | 0,936 | 0,870 |
| SVM (C=3) | HOG | 0,951 | 0,903 |
| K-NN (k=3) | HOG + pixels | 0,944 | **0,909** |
| **SVM (C=10)** | **HOG + pixels** | **0,957** | 0,903 |

- Le **SVM** devance le **K-NN** sur les caractères générés, et **HOG** devance les pixels bruts.
- Sur les vrais caractères, les trois meilleurs modèles sont à égalité (0,90 à 0,91 sur 154 caractères, écart non significatif).
- Le K-NN prédit 3 à 20 fois plus vite que le SVM selon le descripteur (0,2 à 0,7 ms par caractère, contre 2 à 4,2 ms).
- Confusions principales : **O→0** (43 %), **1→I** (12 %), 0→O, 8→B, M→H. Sur beaucoup de plaques, O/0 et I/1 sont dessinés à l'identique. Matrice : `outputs/figures/matrice_confusion_caracteres.png`.

### Lecture complète (41 plaques lisibles)

| | Lecture exacte | Exacte, en confondant O/0 et I/1 | Précision par caractère (1 − CER) |
|---|---|---|---|
| Lecture seule, sur les boîtes annotées | 31,7 % | 43,9 % | 63,8 % |
| **Pipeline complet** (détection → lecture) | **26,8 %** | **41,5 %** | **59,0 %** |

- La segmentation trouve le bon nombre de caractères sur **56 %** des plaques lisibles. Dans ces cas, le classifieur lit **90 %** des caractères correctement.
- **Le maillon faible est donc la segmentation**, pas la détection ni le classifieur.
- Temps médians sur CPU : détection 44 ms par image, segmentation 9 ms et classification 26 ms par plaque, soit **environ 80 ms par image** (variable selon la charge de la machine).

![Exemples sur le test](outputs/figures/galerie_test.jpg)

## Analyse des erreurs et limites

- **Plaques difficiles pour une segmentation classique** : forte perspective (TN 37 C5), plaques sur deux lignes stylisées (AP 29 BP 585), polices à empattements sur fond rouge (UP 16 TC 1366), fonds texturés (plaques américaines « 4GETOIL »), images floues. Les contours y fusionnent ou se fragmentent.
- **Ambiguïtés de forme** (O/0, I/1, 8/B, M/H en police condensée) : le classifieur ne voit qu'un caractère isolé, sans contexte. Les plaques viennent de nombreux pays (Inde, Royaume-Uni, États-Unis, Europe), donc aucune règle de format (« lettres puis chiffres ») n'est applicable à tout le dataset.
- **Écart entre caractères générés et vrais** : 95,7 % sur polices inconnues contre 90 % sur les vrais caractères. Les polices réglementaires (FE-Schrift, Charles Wright…) ne font pas partie des polices Windows utilisées.
- **Honnêteté du protocole** : tous les réglages de la segmentation ont été faits sur la **validation**. Une seule règle (suppression de la bande « GB » quand la boîte détectée l'inclut) a été ajoutée après l'analyse des erreurs du test. Elle a été vérifiée sans régression sur la validation et ne fait gagner que des plaques britanniques. Les 41 transcriptions de test ont été faites à l'œil sur des images parfois basse résolution ; 2 restent incertaines (R362CCL, MH20EE7596).

## Pistes d'amélioration

1. Annoter le texte de quelques centaines de plaques réelles et ajouter leurs caractères segmentés à l'entraînement (adaptation de domaine).
2. Règles de format par pays une fois le pays détecté (ex. Inde : `LL 00 LL 0000`), pour lever O/0 et I/1.
3. Correction de perspective par homographie sur les 4 coins de la plaque, plutôt qu'une simple rotation.
4. Hors cahier des charges : un petit réseau (CRNN) lisant la plaque entière sans segmentation explicite.

## Utilisation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# 0. télécharger le dataset Kaggle et le décompresser dans data/raw/ (images/ + annotations/)
python scripts/01_prepare_dataset.py         # 320x320, format YOLO, découpage sans doublons
python scripts/02_train_detector.py          # YOLOv8n sur CPU (~1 h)
python scripts/03_generate_chars.py          # caractères d'entraînement (~20 s)
python scripts/04_train_classifier.py        # K-NN / SVM, comparaison (~5 min)
python scripts/05_evaluate.py                # métriques sur le test
python scripts/06_figure_pipeline.py data/raw/images/Cars118.png

# lire une plaque
python -m src.pipeline ma_voiture.jpg --out resultat.jpg
```

Les modèles entraînés sont fournis dans `models/` (`plate_yolov8n.pt`, `char_classifier.joblib`) : la lecture fonctionne sans réentraîner.

## Application web « LecturePlaque »

**Lancement** : double-cliquer sur `lancer_app.bat`, ou :

```powershell
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Ouvrir ensuite http://localhost:8000. La documentation interactive de l'API est sur http://localhost:8000/docs. L'application fonctionne **sans internet** : aucune bibliothèque n'est chargée depuis un CDN.

**Architecture** :

```
Navigateur (HTML / CSS / JS)  --HTTP/JSON-->  API FastAPI  -->  pipeline (OpenCV, YOLOv8n, Scikit-Learn)
                                                    \-->  SQLite (historique, corrections)
```

- **Reconnaissance** :
  - entrées : envoi d'une photo (glisser-déposer, Ctrl+V), webcam, ou 12 exemples du jeu de test (réussites et cas difficiles) ;
  - affichage des **4 phases** : image 320x320, binarisation, ouverture / fermeture, plaque recadrée, contours retenus, caractères 28x28 avec les 3 classes les plus probables ;
  - les hésitations (O/0, I/1…) sont signalées en orange ;
  - temps de calcul par phase ;
  - réglages : choix **SVM / K-NN** et seuil de détection, pour comparer en direct.
- **Historique** : chaque analyse est enregistrée. L'utilisateur peut valider ou corriger la lecture, ce qui constitue un jeu de vraies plaques étiquetées, exportable en CSV, pour réentraîner le classifieur.
- **Performances** : les métriques du jeu de test et les figures.
- **Fonctionnement** : la méthode, l'architecture, les limites.

| Route | Rôle |
|---|---|
| `GET /api/sante` | état du serveur et des modèles |
| `POST /api/reconnaitre` | reconnaissance sur une image envoyée (multipart : `image`, `classifieur`, `seuil`) |
| `GET /api/exemples` · `POST /api/exemples/{nom}/reconnaitre` | exemples du jeu de test |
| `GET /api/historique` · `PUT /api/historique/{id}/verification` · `DELETE /api/historique/{id}` | historique, validation / correction, suppression |
| `GET /api/historique/export.csv` | export des lectures vérifiées |
| `GET /api/performances` | métriques du test et figures |

**Choix techniques** :
- Les modèles sont chargés **une seule fois** au démarrage.
- Les entrées sont validées par Pydantic : type d'image, taille ≤ 10 Mo, seuil entre 0,05 et 0,95, classifieur `svm` ou `knn`.
- Les erreurs renvoient des messages clairs (400, 404, 413, 422).
- Les inférences passent une par une (verrou) pour ne pas saturer le CPU.
- Les probabilités affichées pour le SVM sont **calibrées** (méthode de Platt), et non des scores bruts.

**Tests automatiques** (base temporaire, l'historique réel n'est pas touché) :

```powershell
.venv\Scripts\python -m pytest -q
```

## Arborescence

```
app/
  main.py            API FastAPI (routes, validation, chargement des modèles)
  service.py         exécution du pipeline + images de chaque phase
  db.py              historique SQLite
  schemas.py         schémas Pydantic (documentation /docs)
  static/            interface web (index.html, style.css, app.js)
  exemples/          12 images du jeu de test
tests/test_api.py    tests automatiques de l'API (pytest)
lancer_app.bat       lancement en double-clic
src/
  config.py          chemins et paramètres
  preprocessing.py   phase 1 : 320x320, ouverture / fermeture, binarisation
  detection.py       phase 2 : YOLOv8n
  segmentation.py    phase 2 : contours OpenCV
  features.py        phase 3 : normalisation 28x28, pixels, HOG
  synth_chars.py     phase 3 : génération des caractères d'entraînement
  pipeline.py        phase 4 : reconnaissance complète + ligne de commande
scripts/             01 à 06 : préparation, entraînements, évaluation, figures
data/
  splits.csv                     image -> train / val / test (+ groupe de doublons)
  plaques_verite_terrain.csv     texte des plaques de test (annoté à la main)
models/              modèles entraînés
outputs/
  metriques_test.json, resultats_test.csv, classifieur_comparaison.csv
  figures/           pipeline, galerie, matrice de confusion, caractères générés
  runs/detecteur/    courbes d'entraînement YOLO (results.svg, BoxPR_curve.svg...)
```
