# Matrice de conformité au barème

| Réf. | Points | Preuve dans cette livraison | Condition ou limite |
|---|---:|---|---|
| 1.1 | 2,0 | data/processed/provenance.json, scripts/prepare.py, src/preprocessing.py | 100 000 observations et 28 colonnes dans le train Kaggle téléchargé et retraité. Empreinte dans provenance.json. |
| 1.2 | 3,0 | src/analysis.py, results/statistics.csv, pages EDA et Statistical Analysis, rapport | Inférence exploratoire sur janvier, cas complets par variable. |
| 1.3 | 1,0 | src/models.py, results/benchmark.csv | Les trois noyaux font aussi l’objet d’une expérience SVC exacte sur 700 clients, à budget identique avec la comparaison Nyström. |
| 1.4 | 2,0 | scripts/train_v3.py, results/search_*.csv | Cinq plis groupés stratifiés. Deux méthodes de recherche. KNN utilise un sous-ensemble client pour le réglage puis se réajuste sur tout le train. Zero-R exempté. |
| 1.5 | 2,0 | results/benchmark.csv, confusion_*.csv, curves_*.csv | AUC macro OvR et average precision macro. |
| 2.1 | 1,5 | src/app.py, README.md, tests/test_app.py | Lancement local, déploiement optionnel. |
| 2.2 | 1,0 | Page Exploratory Data Analysis | Statistiques, manquants, histogrammes/KDE, fréquences, corrélations, filtres par mois et classe. |
| 2.3 | 1,5 | Formulaire unitaire, import et export CSV | Calibration du SVM sur marges hors pli. Validation navigateur du formulaire et de l’import/export. |
| 3.1 | 1,0 | Structure du ZIP, dépendances, CI | Consulter les règles de publication des données et artefacts avant l’intégration GitHub. |
| 3.2 | 2,0 | README et procédure Git | Contribution individuelle réelle à réaliser et à vérifier sur GitHub. |
| 4.1 | 1,5 | docs/Rapport_MiniProject.pdf et sources | Résultats V3 calculés depuis le panel Kaggle reconstruit. Rapport historique conservé. |
| 4.2 | 1,5 | README.md, docs/Guide.md et docs/Dictionnaire.md | Matrice des rôles proposée. |

La variante évaluée est la classification supervisée. Les algorithmes de clustering du deuxième parcours sont donc hors barème pour ce choix. La publication du dépôt, les contributions réelles, l’inscription et l’envoi final relèvent du groupe. Le déploiement cloud est facultatif. Les preuves d’exécution locale sont dans artifacts/Validation.md.

L’édition V5 conserve les preuves scientifiques V4. La navigation directe et les contrôles du formulaire, du CSV, du PDF et de l’EDA sont documentés dans le [journal de validation](../artifacts/Validation.md) et le [guide V5](Guide_V5.md).
