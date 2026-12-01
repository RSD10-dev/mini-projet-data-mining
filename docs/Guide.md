# Guide utilisateur et développeur

## Utiliser l’application

Lancer `python -m streamlit run src/app.py` depuis la racine. Dans Dataset Explorer, filtrer les lignes par mois et classe. La page Data Quality distingue les valeurs absentes dans le CSV Kaggle et celles invalidées par les règles. Pour comparer des modèles, utiliser le F1 macro, le coût de prédiction et la log-loss conjointement.

Dans Main, ouvrir Credit Score Prediction, renseigner les attributs et cliquer sur Analyze Credit Profile. Load Example Profile combine des valeurs de référence issues du panel. Dans Batch Prediction, télécharger l’en-tête, ajouter une ligne par profil et charger un CSV UTF-8 d’au plus 20 000 lignes. Les valeurs absentes sont imputées, les catégories inconnues restent admissibles et les colonnes requises doivent exister. Les résultats suivent l’ordre des entrées.

Les champs financiers doivent utiliser les unités de la source. Le score de classe académique ne représente pas une probabilité de défaut. Les sensibilités locales comparent le profil à quatre scénarios à un champ. Voir le [guide V5](Guide_V5.md) pour les actions et les exports.

## Modifier le code

Les contrats de données et le pipeline sont dans src/preprocessing.py. src/models.py définit les estimateurs et la lecture des modèles. scripts/train.py expose le découpage et l’évaluation. scripts/train_v3.py ajuste les modèles. scripts/analyze.py calcule les diagnostics après entraînement. Les notebooks réutilisent les fonctions de ces modules. Lancer les tests après toute modification des colonnes, des estimateurs ou des clés de configuration.

## Format des résultats

- `benchmark.csv` contient une ligne par estimateur, le score de validation initial et optimisé, le test final et le coût cumulé de validation et d’entraînement.
- `search_*.csv` contient les paramètres, les scores par pli et les temps de GridSearchCV.
- `confusion_*.csv` suit l’ordre Good, Poor, Standard.
- `curves_*.csv` exporte des points rééchantillonnés pour l’affichage. L’aire PR trapézoïdale et l’average precision sont calculées sur les scores complets. Avec des scores tous ex æquo, l’interpolation jusqu’au point (rappel 0, précision 1) peut rendre l’aire trapézoïdale optimiste. Lire aussi l’average precision.
- `split.json` enregistre les effectifs du protocole.
- `diagnostics.json` identifie le modèle des diagnostics et celui de TreeSHAP.

## Reproduire depuis le brut

Télécharger le fichier train.csv de [Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification), puis le placer localement dans data/raw. Lancer `python -m scripts.run_pipeline --raw data/raw/train.csv --output ../creditscore-reproduction`. Cette opération prépare un nouveau dossier après validation. Réentraîner tous les modèles et régénérer analyses, PDF et notebooks avant de présenter les nouveaux chiffres.

Le ZIP de travail contient la projection pseudonymisée Kaggle et la copie historique pseudonymisée pour audit. Vérifier les droits de redistribution et le risque de réidentification avant tout dépôt public. Le CSV brut contient des identifiants directs et doit rester hors Git. Pour une publication sans copie du panel, fournir les instructions d’acquisition et de préparation ci-dessus.

## Artefacts sérialisés

N’utiliser joblib.load que sur les artefacts locaux dont la provenance est connue. Un lot CSV ne charge aucun modèle externe. Les versions de scikit-learn et des bibliothèques de boosting sont épinglées.

## Exécution des notebooks

Dans un poste local avec Jupyter, utiliser `python -m scripts.notebooks --execute`. Dans un environnement qui bloque les canaux du noyau, `python -m scripts.notebooks --in-process` exécute les mêmes cellules avec IPython et conserve les sorties calculées.
