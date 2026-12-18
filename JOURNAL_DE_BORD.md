# Journal de Bord du Groupe — Projet Contrôle d’Assiduité

> **Rappel du cahier des charges (ENSA Fès) :**
> Ce journal sert de support à la **note individuelle (20 %)**. Chaque membre doit y consigner ses tâches réalisées, ses livrables et les points de blocage résolus semaine après semaine.

---

## 1. Identification du Groupe

- **Établissement :** ENSA Fès — Cycle d’Ingénieur (2ème Année)
- **Dépôt Git :** `[URL du dépôt GitHub / GitLab]`
- **Tableau Kanban :** `[URL Trello / Notion / GitHub Projects]`

| Rôle | Étudiant(e) | Responsabilités principales |
| :--- | :--- | :--- |
| **Chef de projet** | `[Nom Prénom]` | Planning, coordination, points de contrôle, journal de bord, rédaction du rapport final |
| **Ingénieur données** | `[Nom Prénom]` | Collecte des photos, arborescence, prétraitement MTCNN, bibliothèque d’embeddings |
| **Ingénieur modèle** | `[Nom Prénom]` | FaceNet (`512-D`), distance cosinus, seuil, module de vivacité, optimisation latence |
| **Ingénieur interface** | `[Nom Prénom]` | Interface Tkinter lumineuse, affichage webcam temps réel, télémétrie, export CSV |
| **Ingénieur tests & éthique** | `[Nom Prénom]` | Consentements, anonymisation, jeu de test, matrice de confusion, ROC, anti-usurpation |

*(Note : en semaine 4, une rotation des rôles est possible sauf pour le Chef de projet ; indiquez ci-dessous si un échange a eu lieu.)*

---

## 2. Suivi Hebdomadaire par Semaine

### Semaines 1 – 2 : Conception, Consentements & Collecte des Données
**Objectif :** Cahier des charges, consentements signés, arborescence `Photos_Projet/` (`20–25` photos/personne), premier prototype capture.
- **Chef de projet :** `[Tâches réalisées + date]`
- **Ingénieur données :** `[Tâches réalisées + date]`
- **Ingénieur modèle :** `[Tâches réalisées + date]`
- **Ingénieur interface :** `[Tâches réalisées + date]`
- **Ingénieur tests & éthique :** `[Tâches réalisées + date]`
- **Validation Point de Contrôle 1 (Fin semaine 2) :** `[Remarques de l’enseignant]`

---

### Semaines 3 – 4 : Implémentation & Bibliothèque d’Embeddings
**Objectif :** Pipeline complet (Webcam → MTCNN → Alignement → FaceNet `512-D` → Distance cosinus + Vivacité), sauvegarde SQLite / `.npy`.
- **Chef de projet :** `[Tâches réalisées + date]`
- **Ingénieur données :** `[Tâches réalisées + date]`
- **Ingénieur modèle :** `[Tâches réalisées + date]`
- **Ingénieur interface :** `[Tâches réalisées + date]`
- **Ingénieur tests & éthique :** `[Tâches réalisées + date]`
- **Validation Point de Contrôle 2 (Fin semaine 4) :** `[Remarques de l’enseignant]`

---

### Semaine 5 : Évaluation, ROC & Tests Anti-Usurpation
**Objectif :** `5–10` photos de test séparées par personne, matrice de confusion, courbe ROC (`0,30`–`0,80`), choix du seuil optimal, `10` essais webcam/étudiant, tests photo imprimée + téléphone.
- **Chef de projet :** `[Tâches réalisées + date]`
- **Ingénieur données :** `[Tâches réalisées + date]`
- **Ingénieur modèle :** `[Tâches réalisées + date]`
- **Ingénieur interface :** `[Tâches réalisées + date]`
- **Ingénieur tests & éthique :** `[Tâches réalisées + date]`
- **Validation Point de Contrôle 3 (Fin semaine 5) :** `[Seuil retenu + résultats observés]`

---

### Semaines 6 – 7 : Déploiement en Conditions Réelles, Rapport & Soutenance
**Objectif :** Test en conditions réelles (comparaison appel manuel), finalisation du rapport (`≤ 6 pages`), préparation présentation (`10 min`) et purge RGPD post-démo.
- **Chef de projet :** `[Tâches réalisées + date]`
- **Ingénieur données :** `[Tâches réalisées + date]`
- **Ingénieur modèle :** `[Tâches réalisées + date]`
- **Ingénieur interface :** `[Tâches réalisées + date]`
- **Ingénieur tests & éthique :** `[Tâches réalisées + date]`

---

## 3. Journal des Décisions Techniques & Problèmes Résolus

| Date | Problème rencontré | Décision / Solution appliquée | Responsable |
| :--- | :--- | :--- | :--- |
| `[JJ/MM]` | Lenteur de l’inférence sur 3 images consécutives | Passage au traitement par lot `encode_batch` et redimensionnement `640 px` en capture | `[Nom]` |
| `[JJ/MM]` | Contournement naïf de la vivacité par translation d’image | Ajout du contrôle yeux/bouche + parallaxe des 5 points clés MTCNN | `[Nom]` |
| `[JJ/MM]` | Re-calcul des embeddings à chaque ouverture | Persistance locale SQLite (`data/assiduite.db`) + export `.npy` | `[Nom]` |
| `[JJ/MM]` | `[Autre problème terrain / éclairage / seuil]` | `[Action corrective]` | `[Nom]` |

---

## 4. Répartition de la Présentation Orale (10 minutes)

1. **Énoncé du problème et motivation (2 min)** — `[Nom Prénom]`
2. **Données et méthode : MTCNN, FaceNet, vivacité (3 min)** — `[Nom Prénom]`
3. **Résultats : matrice, ROC, latence, anti-usurpation + Démo en direct (3 min)** — `[Nom Prénom]`
4. **Leçons apprises, limites et éthique (2 min)** — `[Nom Prénom]`
