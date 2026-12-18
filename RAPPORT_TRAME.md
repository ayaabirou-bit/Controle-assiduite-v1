# Rapport Technique — Système de Contrôle d’Assiduité par Reconnaissance Faciale

> **Consigne du cahier des charges (ENSA Fès — 2ème Année Cycle d’Ingénieur) :**
> Ce document final doit rester **≤ 6 pages** une fois mis en forme (Word / LaTeX / PDF) et inclure obligatoirement : le diagramme d’architecture, la matrice de confusion, la courbe ROC, les résultats chiffrés et la discussion des limites et de l’éthique.
> Tous les champs `[À COMPLÉTER]` doivent contenir vos **vraies mesures** obtenues avec l’application.

---

**Établissement :** École Nationale des Sciences Appliquées de Fès (ENSA Fès) — USMBA
**Filière / Niveau :** 2ème Année Cycle d’Ingénieur
**Groupe :** `[Nom / Numéro du groupe]`
**Membres & Rôles :**
- Chef de projet : `[Nom Prénom]`
- Ingénieur données : `[Nom Prénom]`
- Ingénieur modèle : `[Nom Prénom]`
- Ingénieur interface : `[Nom Prénom]`
- Ingénieur tests & éthique : `[Nom Prénom]`

**Date :** `[JJ/MM/2026]`

---

## 1. Introduction, Problème Métier et Limites du Système

### 1.1 Contexte et objectifs
L’appel nominal manuel en début de séance est chronophage et exposé à l’usurpation d’identité (signature par un tiers). Ce projet implémente un système local, léger et autonome de contrôle d’assiduité par reconnaissance faciale, déployable sur ordinateur portable sans dépendance au cloud.

### 1.2 Périmètre et hypothèses retenues
Conformément aux spécifications, le prototype repose sur un cadre maîtrisé :
- **Ensemble fermé (closed-set)** : seuls les étudiants inscrits dans la base locale sont reconnus ; toute personne hors base ou dépassant le seuil de distance cosinus est classée `Non reconnu`.
- **Passage séquentiel** : détection d’**un seul visage à la fois** devant la webcam (`len(boxes) == 1`).
- **Mécanisme de secours** : validation manuelle par l’enseignant directement depuis la liste d’appel en cas de faux rejet.

---

## 2. Choix Technologiques et Architecture Logicielle

### 2.1 Pile technique retenue
| Couche | Choix implémenté | Justification technique |
| :--- | :--- | :--- |
| **Détection & alignement** | **MTCNN** (`facenet-pytorch`) | Détection robuste + 5 points clés faciaux (yeux, nez, bouche) permettant un recalage affine (`160 × 160` px). |
| **Extraction de caractéristiques** | **FaceNet — `InceptionResnetV1` (`vggface2`)** | Embeddings normalisés de dimension **512-D** ; inférence locale CPU en lot (`encode_batch`). |
| **Décision / Similarité** | **Distance cosinus** | Comparaison $d = 1 - \mathbf{M}\cdot\hat{v} \in [0, 2]$ avec seuil réglable (`0,30` à `0,80`, `0,50` par défaut). |
| **Détection de vivacité** | **Analyse sur 3 images consécutives** | Dynamique locale yeux/bouche + mouvement global + parallaxe géométrique des 5 points clés + détection de support rigide. |
| **Interface utilisateur** | **Tkinter** (`app.py`, `ui_theme.py`, `ui_charts.py`) | Interface multi-onglets hors-ligne (Contrôle en direct, Évaluation & ROC, Protocole 10 essais, Profils & Éthique). |
| **Stockage local** | **SQLite (`data/assiduite.db`) + `.npy` + CSV** | Persistance des embeddings moyens, historique des séances, auto-sauvegarde CSV (`exports/`) et purge RGPD. |

### 2.2 Pipeline temps réel (Diagramme d’architecture)

```mermaid
flowchart LR
    A["Webcam (3 images, Δt = 0,18 s)"] --> B["MTCNN (Visage unique, conf. >= 0,90)"]
    B --> C["Alignement affine yeux (160x160)"]
    C --> D["Vivacité 3 frames (Yeux/Bouche + Parallaxe 3D)"]
    C --> E["FaceNet VGGFace2 (Batch 512-D)"]
    D --> F["Décision : Distance cosinus <= Seuil & Vivacité OK"]
    E --> F
    F --> G["Liste d'appel + SQLite + Auto-CSV"]
```

*(Vous pouvez également insérer ici une capture d’écran du diagramme affiché dans l’onglet **Profils, SQLite/.npy & Éthique** de l’application.)*

### 2.3 Structure modulaire du code
- `core.py` : classe `FaceNet`, construction de la bibliothèque `Profiles`, algorithme de vivacité `assess_liveness` / `check_burst`, évaluation `evaluate()` (matrice de confusion, ROC, AUC, seuil optimal).
- `storage.py` : base SQLite `LocalStore` (tables `profiles`, `profile_hashes`, `sessions`, `attendance_records`, `trial_logs`), export/import `.npy` et purge RGPD `purge_all()`.
- `app.py`, `ui_theme.py`, `ui_charts.py` : cockpit temps réel, tracé vectoriel ROC, heatmap de matrice de confusion, banc d’essai et gestion des consentements.

---

## 3. Ingénierie des Données et Protocole Expérimental

### 3.1 Collecte et séparation stricte Inscription / Test
- **Participants inscrits :** `[Nombre d’étudiants]` profils (`[P01..Pxx]`).
- **Jeu d’inscription (`inscription/`) :** `[20–25]` photos par personne (postures, éclairages et expressions variés). L’embedding moyen unitaire de chaque étudiant est calculé puis persisté en SQLite.
- **Jeu de test indépendant (`test/`) :** `[5–10]` photos par personne, capturées lors d’une **séance distincte** (autre lieu / éclairage).
- **Contrôle anti-fuite de données :** l’application calcule l’empreinte SHA-256 (`image_digest`) de chaque image et bloque automatiquement tout doublon entre `inscription/` et `test/` ou entre deux profils.

### 3.2 Cohérence intra-profil mesurée
| Identifiant | Nb photos inscription | Cohérence intra-profil | Nb photos test |
| :--- | :---: | :---: | :---: |
| `P01` | `[ ]` | `[ %]` | `[ ]` |
| `P02` | `[ ]` | `[ %]` | `[ ]` |
| `P03` | `[ ]` | `[ %]` | `[ ]` |
| `...` | `[ ]` | `[ %]` | `[ ]` |

---

## 4. Résultats Expérimentaux et Validation

### 4.1 Évaluation sur le jeu de test indépendant (`evaluate()`)
*(Données issues de `metriques.json`, `matrice_confusion.csv` et `roc.svg` générés via l’onglet **Évaluation & ROC**.)*

| Métrique | Objectif cahier des charges | Valeur obtenue | Conforme |
| :--- | :---: | :---: | :---: |
| **Précision (Accuracy)** | $\ge 90\ \%$ | `[ %]` | `[Oui / Non]` |
| **FAR (Fausse acceptation)** | $< 5\ \%$ | `[ %]` | `[Oui / Non]` |
| **FRR (Faux rejet)** | $< 5\ \%$ | `[ %]` | `[Oui / Non]` |
| **Temps moyen / image** | $< 2,0\ \text{s}$ | `[ s]` | `[Oui / Non]` |
| **AUC (Aire sous ROC)** | Proche de `1,0` | `[ ]` | — |
| **Seuil final retenu** | `0,30` – `0,80` | `[ ]` | — |

> **Insérer ici :**
> 1. Capture ou tableau de la **Matrice de confusion** (`matrice_confusion.csv`).
> 2. Graphique de la **Courbe ROC** (`roc.svg`) et justification du compromis FAR/FRR choisi pour le seuil final.

### 4.2 Banc d’essai webcam en conditions réelles (10 passages / étudiant)
*(Données exportées depuis l’onglet **Protocole 10 Essais & Anti-Usurpation** → `protocole_essais.csv`.)*
- **Nombre total de passages réels :** `[10 × nb étudiants]`
- **Taux de reconnaissance en direct :** `[ %]`
- **Latence moyenne capture → résultat :** `[ s]` (à comparer avec `0,187 s` observés pour le seul forward batch CPU FaceNet sur 3 visages `160×160`).

### 4.3 Tests anti-usurpation (Vivacité)
| Scénario d’attaque | Nb d’essais | Essais bloqués | Taux de blocage (Objectif : 100 %) |
| :--- | :---: | :---: | :---: |
| Photo imprimée immobile | `[ ]` | `[ ]` | `[ %]` |
| Photo imprimée en mouvement | `[ ]` | `[ ]` | `[ %]` |
| Photo sur écran de téléphone immobile | `[ ]` | `[ ]` | `[ %]` |
| Photo sur écran de téléphone déplacée | `[ ]` | `[ ]` | `[ %]` |

### 4.4 Comparaison avec l’appel manuel en séance réelle
- **Durée appel manuel :** `[ ]` | **Durée contrôle biométrique :** `[ ]`
- **Écarts observés et recours à la confirmation manuelle :** `[Décrire ici les cas où l’enseignant a utilisé le bouton de secours]`.

---

## 5. Discussion Critique : Limites, Risques Éthiques et Perspectives

### 5.1 Limites techniques observées
1. **Sensibilité à l’éclairage et aux variations extrêmes** (contre-jour, lunettes teintées, fort profil) pouvant augmenter le FRR.
2. **Contraintes opérationnelles** : traitement mono-visage (un étudiant à la fois devant la caméra) et fonctionnement en ensemble fermé.
3. **Limites de la vivacité logicielle** : bien que le couplage *mouvement local yeux/bouche + parallaxe 3D + détection de support rigide* bloque les photos statiques et les translations rigides simples, une **vidéo haute définition** jouée face à la caméra reste un vecteur d’attaque difficile sans capteur de profondeur (caméra IR/RGB-D) ou défi actif aléatoire (*cligner deux fois*, *tourner à gauche*).

### 5.2 Conformité et éthique
- **Consentement éclairé écrit** : recueilli auprès de chaque participant avant toute capture (modèle généré dans l’application précisant finalité, durée de conservation et droit à l’effacement).
- **Anonymisation et souveraineté locale** : utilisation d’identifiants codifiés (`P01..Pxx`), aucun envoi vers le cloud, exclusion des données sensibles du dépôt Git via `.gitignore`.
- **Droit à l’effacement** : suppression immédiate de toutes les tables SQLite et journaux après la démonstration grâce au module **Purger toutes les données**.
- **Équité et secours humain** : la décision finale reste sous le contrôle de l’enseignant (confirmation manuelle), évitant toute pénalisation injuste liée à un faux rejet ou un biais d’éclairage.

---

## 6. Conclusion et Perspectives
`[Synthétiser en 4–5 lignes les résultats atteints, l’adéquation avec les critères d’ingénierie (Précision >= 90 %, FAR/FRR < 5 %, latence < 2 s), et les pistes d’amélioration : déploiement sur Raspberry Pi 5 avec quantification/distillation, défi actif aléatoire pour l’anti-spoofing vidéo, détection multi-visages.]`
