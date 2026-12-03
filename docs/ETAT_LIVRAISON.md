# État de livraison — CreditScore Intelligence

## Base et périmètre

Cette livraison est construite à partir de l'archive du dépôt GitHub `mini-projet-data-mining-main (8).zip`, dont l'identifiant de commit embarqué est `31beeb5f6b663d511f8ef9846109c673738d4faf`. Elle conserve l'architecture existante.

## Améliorations documentaires apportées

- Ajout de `docs/Rapport_Projet.pdf`, rapport condensé de 23 pages conforme à la plage de 15 à 30 pages demandée.
- Conservation du document précédent de 69 pages sous `docs/Rapport_MiniProject_69p_Reference.pdf` comme référence détaillée, sans le présenter comme le rapport principal demandé.
- Ajout de la présente matrice de conformité et du plan de répartition dans l'ordre RSD10, RSD12, SIAD23, SIAD21.
- Clarification de la limite scientifique : classification d'une étiquette observée, sans prétention de prédiction du défaut futur ou de décision bancaire réelle.

## Éléments techniques déjà présents dans l'archive

- `Pipeline` scikit-learn et `ColumnTransformer` dans `src/preprocessing.py`.
- Contrôles de séparation groupée et tests anti-fuite dans les scripts et tests.
- Tests Kruskal–Wallis, Khi-deux, Shapiro–Wilk et Mann–Whitney dans `src/analysis.py`. Attention : `results/statistics.csv` présent dans l’archive ne contient actuellement que les lignes Kruskal–Wallis et Khi-deux ; il faut le régénérer avec le panel pour démontrer les quatre familles dans les résultats livrés.
- Application Streamlit à quinze routes dans `src/app.py` et `src/ui/`, avec un dixième graphique distinct ajouté à la vue EDA (composition mensuelle des classes).
- Validation CSV par lot jusqu'à 20 000 lignes dans `src/batch.py`.
- Benchmark de treize modèles, dont Zero-R, dans `results/benchmark.csv`.

## Limites connues de cette archive

- Le panel `data/processed/panel.csv.gz` n'est pas inclus dans le ZIP analysé.
- Les modèles sérialisés `models/*.joblib` ne sont pas inclus. La prédiction locale nécessite leur entraînement ou leur mise à disposition séparée depuis une source de confiance.
- Streamlit n'est pas installé dans l'environnement d'analyse utilisé pour cette préparation ; les vues n'ont donc pas pu être exécutées ici.
- Les tests dépendant du panel réel doivent être lancés après acquisition/préparation des données selon le guide.
- Les contributions individuelles doivent être démontrées par les commits réels de chaque membre sur GitHub.

## Avant publication

1. Installer les dépendances avec `requirements-dev.txt`.
2. Préparer le panel autorisé et entraîner/recharger les modèles de confiance.
3. Exécuter `python -m compileall -q src scripts tests` puis `python -m pytest -q`.
4. Lancer Streamlit et tester les quatre volets, le CSV et les exports.
5. Vérifier `.gitignore`, absence de secrets, données personnelles et artefacts non autorisés.
6. Vérifier GitHub Actions et la visibilité publique du dépôt `main`.

**Statut : version documentaire améliorée, livraison technique complète à confirmer par les contrôles ci-dessus.**
