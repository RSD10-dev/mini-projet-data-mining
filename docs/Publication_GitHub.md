# Intégrer la livraison au dépôt du groupe

Dépôt cible du groupe : [RSD10-dev/mini-projet-data-mining](https://github.com/RSD10-dev/mini-projet-data-mining). Faire une branche d’intégration à partir de sa branche principale actuelle. Importer les fichiers extraits plutôt que déposer le ZIP dans l’historique Git.

1. Cloner le dépôt, vérifier la branche de base, puis créer `release/v5-professional`.
2. Copier les répertoires et fichiers du projet, conserver l’historique Git existant et vérifier `git status --ignored`. Les fichiers déjà suivis ne sont pas neutralisés par .gitignore.
3. Vérifier que les CSV bruts, archives de source, credentials et modèles non autorisés ne figurent pas parmi les changements. Si l’ancien dépôt contient du brut, prévenir le groupe et vérifier son historique avant tout partage.
4. Ouvrir les Pull Requests réelles et demander une relecture croisée. Vérifier Windows et Linux dans Actions. Seuls les codes étudiants figurent dans les documents.
5. Pour l’évaluation et l’exécution immédiate, fournir le ZIP complet par le canal autorisé du cours. Si le groupe peut partager les dérivés publiquement après examen, les distribuer comme fichiers de release plutôt que committer les gros fichiers binaires. Vérifier `artifacts/sha256.json` après extraction avec `python -m scripts.verify_final`.

## Données et confidentialité

Les métadonnées Kaggle de la version 1, identifiant 2289007, indiquent **CC0: Public Domain**. Cela concerne la licence indiquée par le fournisseur. Une licence ne confirme pas la confidentialité des lignes, et les deux panels livrés restent pseudonymisés. Le projet évite la diffusion publique des lignes et des modèles par défaut, car certaines familles comme le KNN conservent des représentations d’entraînement. Le CSV brut reste local. [Jeu Kaggle](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) · [Métadonnées de l’API](https://www.kaggle.com/api/v1/datasets/view/parisrohan/credit-score-classification) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)

| Code | Travail réel proposé avant le rendu | Relecture |
|---|---|---|
| RSD10 | Vérifier les fichiers suivis, préparer la branche et contrôler les empreintes | SIAD21 |
| RSD12 | Rejouer les métriques, vérifier l’ordre des classes et la calibration | SIAD23 |
| SIAD21 | Relire les inférences de janvier et contrôler les figures du rapport | RSD10 |
| SIAD23 | Lancer la version Windows et contrôler navigation, import et export | RSD12 |

Les tâches ci-dessus sont une répartition proposée. Les commits et PR résultent des travaux réellement effectués par chaque membre.

Le correctif V5 est fourni comme archive d’application locale. Appliquez-le à une copie de la V4 complète avant de l’intégrer dans votre branche. Les checks Git de l’équipe restent distincts des tests locaux.
