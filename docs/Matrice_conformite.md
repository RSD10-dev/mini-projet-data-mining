# Matrice de conformité au retour du chargé de cours

Cette matrice distingue les éléments **présents dans les sources du dépôt** des éléments **à valider par exécution**. Une présence de code ou de capture ne constitue pas à elle seule une preuve d'exécution sur l'environnement du professeur.

| Exigence | Preuve dans le dépôt | État sur la base du ZIP | Contrôle restant |
|---|---|---|---|
| Pipeline hermétique `Pipeline` + `ColumnTransformer` | `src/preprocessing.py`, `tests/test_pipeline.py` | Implémenté dans le code | Rejouer les tests avec le panel réel et les dépendances installées |
| Pas de fuite train/test | `scripts/train.py`, `results/split.json`, test `test_disjoint_groups` | Protocole groupé documenté | Reproduire split et validation croisée sur données autorisées |
| Qualité des données | `src/ui/analytics.py`, `results/quality.csv`, `results/kaggle_quality.csv` | Vue et résultats présents | Vérifier l'affichage interactif et les doublons/types en exécution |
| EDA avec au moins 10 figures | `src/ui/analytics.py` (histogrammes, KDE, boxplot, violin, scatter, catégories, donut, corrélations, manquants, etc.) | Plusieurs graphiques distincts présents dans le code | Démontrer au moins dix graphiques dans l'application et les commenter |
| Tests statistiques distincts | `src/analysis.py`, `results/statistics.csv` | Kruskal–Wallis, Khi-deux, Shapiro–Wilk et Mann–Whitney présents | Les 23 analyses sont présentes : 3 Kruskal–Wallis, 2 Khi-deux, 9 Shapiro–Wilk et 9 Mann–Whitney U ; p-values BH, hypothèses et tailles d’effet sont enregistrées |
| Baseline et benchmark | `src/models.py`, `results/benchmark.csv` | 13 candidats incluant Zero-R | Vérifier cohérence avec les artefacts et la partition du rapport |
| Import CSV par lot | `src/batch.py`, `src/ui/prediction.py` | Validation de schéma et limite de 20 000 lignes présentes | Tester fichiers valides, invalides, limites et colonnes manquantes |
| Export prédictions | `src/ui/prediction.py`, `src/models.py` | Code d'export présent | Tester téléchargement CSV dans Streamlit |
| Explicabilité | `src/ui/experiments.py`, `results/permutation.csv`, `results/pdp.csv`, `assets/shap_*.png` | Preuves et vues présentes | Vérifier les dépendances optionnelles et documenter les limites |
| Rapport PDF 15–30 pages | `docs/Rapport_Projet.pdf` | Rapport condensé : 23 pages, copié sous les deux noms exigés (`Rapport_Projet.pdf` et `Rapport_MiniProject.pdf`) | Relecture humaine, contrôle des figures et cohérence finale après changements |
| README et reproduction | `README.md`, `requirements*.txt`, `scripts/run_pipeline.py` | Documentation et scripts présents | Test d'installation propre Windows/Linux |
| Collaboration Git authentique | Historique GitHub, commits de chaque membre | À établir par l'équipe | Chaque membre doit committer sous son compte ; aucune attribution artificielle |
| Dépôt public évalué sur `main` | Dépôt GitHub configuré | À confirmer sur GitHub | Vérifier visibilité publique, dernier commit, CI verte et fichiers publiés |

## Résultats numériques cités dans le rapport

Les tableaux du rapport sont dérivés des fichiers `results/benchmark.csv`, `results/statistics.csv`, `results/quality.csv`, `results/split.json` et `data/processed/provenance.json` fournis dans l'archive. Ils doivent être régénérés si les données ou le protocole changent.

## Réserves de livraison

- La livraison complète contient `data/processed/panel.csv.gz` et 13 pipelines `models/*.joblib`. Les 9 tests du pipeline ont été exécutés avec ces fichiers. La suite Streamlit automatisée reste à rejouer dans un environnement où Streamlit est installé.
- Le nombre de pages du nouveau rapport est conforme à la plage demandée, mais son contenu doit être relu par l'équipe et validé par l'enseignant.
- L'état « implémenté dans le code » ne signifie pas que le critère a été validé sur l'ordinateur du professeur.
