# Vision Présence v2.0 — Contrôle d’assiduité biométrique (ENSA Fès)

Système complet de contrôle d’assiduité basé sur la reconnaissance faciale locale (**MTCNN + FaceNet 512-D**), conforme au cahier des charges du projet Cycle d’Ingénieur.

## 1. Lancer l’application sous Windows

Exécutez `.\Demarrer.cmd` (ou double-cliquez dessus). L’application démarre instantanément et recharge automatiquement les profils sauvegardés dans la base locale SQLite (`data/assiduite.db`).

### Première installation sur un autre ordinateur

1. Décompressez le dossier dans un emplacement avec droits d’écriture.
2. Installez [Python 3.12 pour Windows (64 bits)](https://www.python.org/downloads/release/python-31210/) avec Tcl/Tk.
3. Lancez `Demarrer.cmd` (installe automatiquement `requirements.txt` dans `.venv`).

## 2. Fonctionnalités niveau ingénieur incluses

L’interface lumineuse propose **3 thèmes clairs** (*Azure Studio*, *Menthe & Indigo*, *Corail Campus*) et **4 espaces de travail** :

1. **Contrôle en Direct** :
   - Prévisualisation webcam avec **cadre de détection + 5 points clés MTCNN en temps réel**.
   - Vérification de **vivacité anti-usurpation** sur 3 images consécutives (dynamique yeux/bouche + parallaxe géométrique 3D).
   - Télémétrie en direct : latence (objectif `< 2,0 s`), distance cosinus, score de vivacité, cadence FPS.
   - Liste d’appel avec filtrage, confirmation manuelle de secours par l’enseignant et **sauvegarde automatique en CSV** (`exports/`) + SQLite.
2. **Évaluation & ROC** :
   - Évaluation complète sur le jeu de test indépendant (`test/`).
   - Cartes KPI avec vérification des cibles (`Précision >= 90 %`, `FAR < 5 %`, `FRR < 5 %`, `Temps < 2,0 s`).
   - **Courbe ROC interactive** avec **AUC** et suggestion automatique du **seuil optimal** (indice de Youden).
   - **Matrice de confusion visuelle** + exports `matrice_confusion.csv`, `roc.csv`, `roc.svg`, `metriques.json`.
3. **Protocole 10 Essais & Anti-Usurpation** :
   - Enregistrement chronométré des **10 passages webcam par étudiant** et des **tests d’usurpation** (photo imprimée / écran téléphone) avec calcul du taux de blocage (objectif `100 %`) et export `protocole_essais.csv`.
4. **Profils, SQLite/.npy & Éthique (RGPD)** :
   - Stockage persistant des embeddings moyens en **SQLite** et export/import **.npy + JSON** (`bibliotheque_embeddings.npy`).
   - Audit de cohérence intra-profil des photos d’inscription.
   - Gestion des **consentements éclairés** par identifiant anonymisé, générateur de formulaire de consentement et bouton **Purger toutes les données** (droit à l’effacement après démonstration).

## 3. Structure du dossier `Photos_Projet`

```text
Photos_Projet/
  P01/
    inscription/   (20 à 25 photos recommandées)
    test/          (5 à 10 photos prises séparément)
  P02/
    inscription/
    test/
  ...
```

## 4. Architecture du code

- `app.py` : interface studio multi-onglets, capture webcam temps réel, télémétrie et séances.
- `core.py` : pipeline MTCNN, alignement par les yeux (`160×160`), FaceNet (`512-D` batch), détection de vivacité, évaluation ROC/AUC et matrice de confusion.
- `storage.py` : persistance locale SQLite (`data/assiduite.db`), export/import `.npy`, journaux d’essais et purge RGPD.
- `ui_theme.py` & `ui_charts.py` : palettes lumineuses, courbe ROC vectorielle, matrice de confusion et diagramme d’architecture.
- `tests/test_suite.py` : tests automatisés du pipeline, du stockage et de l’interface.
