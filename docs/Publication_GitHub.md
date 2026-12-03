# Intégrer la livraison au dépôt du groupe

Dépôt cible du groupe : [RSD10-dev/mini-projet-data-mining](https://github.com/RSD10-dev/mini-projet-data-mining). Travailler sur la branche `main` existante, seule branche évaluée par le professeur. Ne pas créer de branche de livraison parallèle. Importer les fichiers extraits plutôt que déposer le ZIP dans l’historique Git.

1. Ouvrir le dépôt existant, vérifier la branche `main` et préserver son historique Git.
2. Intégrer les fichiers utiles du ZIP, en incluant le panel pseudonymisé et, après validation de l'équipe, les modèles joblib de la livraison V5 ; ne jamais copier les données brutes, les secrets ou les environnements virtuels. Les fichiers déjà suivis ne sont pas neutralisés par .gitignore.
3. Faire travailler les membres dans l’ordre du document `docs/REPARTITION_EQUIPE.md` : RSD10, RSD12, SIAD23, SIAD21. Chaque membre utilise son propre compte et ne commite que ses modifications réelles.
4. Vérifier les diffs et les tests après chaque intégration. Ne pas réécrire les auteurs de commits et ne pas créer de contributions artificielles.
5. À la fin, vérifier Windows et Linux dans GitHub Actions, la visibilité publique du dépôt et la branche `main`. Ne pousser la version finale qu’après validation des tests et de la revue des fichiers publiés.

## Données et confidentialité

Les métadonnées Kaggle de la version 1, identifiant 2289007, indiquent **CC0: Public Domain**. Cela concerne la licence indiquée par le fournisseur. Une licence ne confirme pas la confidentialité des lignes, et les deux panels livrés restent pseudonymisés. Le panel publié est pseudonymisé et ne contient pas les identifiants directs. Les artefacts joblib, notamment KNN, peuvent conserver des représentations dérivées de l'apprentissage : leur publication sur GitHub doit être validée par l'équipe après contrôle de provenance, de licence et de confidentialité. Les modèles livrés dans l'archive servent aux tests locaux ; ne les pousser sur le dépôt public qu'après cette validation. Le CSV brut reste local. [Jeu Kaggle](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) · [Métadonnées de l’API](https://www.kaggle.com/api/v1/datasets/view/parisrohan/credit-score-classification) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)

| Code | Travail réel proposé avant le rendu | Relecture |
|---|---|---|
| RSD10 | Vérifier les fichiers suivis, préparer la branche et contrôler les empreintes | SIAD21 |
| RSD12 | Rejouer les métriques, vérifier l’ordre des classes et la calibration | SIAD23 |
| SIAD21 | Relire les inférences de janvier et contrôler les figures du rapport | RSD10 |
| SIAD23 | Lancer la version Windows et contrôler navigation, import et export | RSD12 |

Les tâches ci-dessus sont une répartition proposée. Les commits et PR résultent des travaux réellement effectués par chaque membre.

Cette archive constitue une version complète de travail issue du dépôt GitHub et de la livraison V5. Importer les fichiers dans le dépôt existant en préservant `.git` et l'historique. Les checks Git de l’équipe restent distincts des tests locaux.
