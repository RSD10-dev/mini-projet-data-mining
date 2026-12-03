# Audit académique final · Version 1.0

Barème du cahier des charges, sections 7 et 9. Les preuves concernent la livraison ZIP et les exécutions locales. Le parcours retenu est la classification supervisée.

| Réf. et points | Exigence officielle et réalisation | Preuve et vérification | Résultat et réserve |
|---|---|---|---|
| 1.1 · 2 | Données volumineuses, nettoyage, encodage et normalisation | Provenance, src/preprocessing.py, notebooks 01–02 et contrôle brut→panel | 100 000 × 28 avant projection et 100 000 × 24 après. Imputation, bornage, one-hot et standardisation ajustés dans les plis. |
| 1.2 · 3 | EDA et au moins deux analyses statistiques justifiées | Carnets 01 et 04, figures, results/statistics.csv | Quatre familles de tests (23 analyses), degrés de liberté, BH, tailles d’effet. Une ligne par client en janvier, indépendance entre personnes supposée. |
| 1.3 · 1 | Algorithmes classiques du cours et comparaison | src/models.py, modèles sérialisés, replay exhaustif | Treize modèles rechargés, Zero-R et toutes les familles obligatoires. |
| 1.4 · 2 | GridSearchCV ou RandomizedSearchCV, minimum cinq plis | src/search_v3.py, results/search_*.csv, scripts/verify_v3.py | Cent configurations principales et 28 configurations dans l’étude additionnelle des noyaux. KNN réglé sur 3 000 clients, réajusté sur tout le train. |
| 1.5 · 2 | Matrices, ROC et métriques comparatives | results/benchmark.csv, per_class.csv, courbes et test_predictions.csv.gz | 260 000 prédictions rejouées, F1, log-loss et Brier vérifiés, bootstrap par client. Test interne réutilisé. |
| 2.1 · 1,5 | Application locale stable | src/app.py, Pytest, Chromium et scripts de lancement | Quinze pages et navigation vérifiées sous Linux. Windows prévu dans le workflow. |
| 2.2 · 1 | Les six éléments du dashboard EDA | Page EDA, test de filtrage | Descriptifs, manque, histogramme/KDE, fréquences, Spearman et filtres. |
| 2.3 · 1,5 | Prédiction interactive et confiance | Formulaire, src/batch.py, test navigateur | Probabilités, lot valide, erreurs de schéma et export. Usage académique. |
| 3.1 · 1 | Arborescence du dépôt et dépendances | README, .github, requirements, scripts, contrôle ZIP | Structure locale vérifiée, intégration du dépôt restant à confirmer. |
| 3.2 · 2 | Contributions Git individuelles authentiques | Publication_GitHub.md | À démontrer par l’équipe avec ses commits et PR réelles. |
| 4.1 · 1,5 | Rapport scientifique PDF à l’emplacement requis | docs/Rapport_Projet.pdf, scripts/report.py | Rapport condensé de 23 pages généré à partir des résultats CSV ; relecture finale et actualisation après recalcul à effectuer. |
| 4.2 · 1,5 | README avec installation, rôles, résultats | README.md et ses liens, captures réelles | Installation propre Linux et lancement vérifiés. Rôles proposés. |

**Total du barème : 20 points.** Sur les 18 points hors contributions individuelles, une estimation prudente est **16 à 17/18**, sous réserve de l’appréciation de l’enseignant, de la publication conforme et de la démonstration Windows. Les deux points de contributions individuelles sont réservés à la vérification Git. Cette estimation n’est pas une note officielle.

## Écarts V3 → V4

- Brier et métriques par classe, export des prédictions rejouées et vérification numérique des métriques, confusion et intervalles bootstrap.
- Étude secondaire du SVM polynomial aux degrés 2 et 3. Les treize candidats principaux et leur protocole de sélection sont conservés.
- EDA élargie, degrés de liberté documentés, notebooks rejoués et sources de génération préservées.
- Validation des entrées CSV et test du téléchargement du rapport, scripts de lancement et reproduction en espace isolé.
- Licence indiquée consignée, artefacts historiques séparés et guide de publication avec contributions à effectuer.
