# CreditScore Intelligence V5 · Professional Edition

Projet universitaire de fouille de données · 2026–2027 · RSD10 / RSD12 / SIAD21 / SIAD23

Classification supervisée de **Good**, **Poor** et **Standard** à partir de 100 000 observations mensuelles de 12 500 clients. Le modèle reproduit une catégorie présente dans le dataset. La tâche ne mesure ni le défaut futur ni l’éligibilité à un prêt.

## Sommaire

- [Question et données](#question-et-données)
- [Protocole scientifique](#protocole-scientifique)
- [Résultats](#résultats)
- [Application Streamlit](#application-streamlit)
- [Installation et reproduction](#installation-et-reproduction)
- [Organisation du projet](#organisation-du-projet)
- [Parcours des notebooks](#parcours-des-notebooks)
- [Limites](#limites)
- [Organisation de l’équipe](#organisation-de-léquipe)
- [Références et documentation](#références-et-documentation)

## Question et données

Peut-on retrouver la classe du score courant d’un **client absent de l’ajustement**, avec des observations construites de la même manière que le train Kaggle ? L’observation est le **client–mois**. Le groupe de rééchantillonnage est le client, puisque ses huit lignes partagent l’historique et souvent des caractéristiques statiques.

Le [jeu officiel Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) fournit un train de **100 000 lignes et 28 colonnes**. La V3 a récupéré et lu ce train. Le panel livré est une projection pseudonymisée de 24 colonnes : 21 variables, groupe, mois et cible. Les identifiants directs et le fichier brut sont exclus de la diffusion. Le train historique pseudonymisé du ZIP précédent est conservé pour comparaison. L’égalité des clés et des étiquettes entre éditions a été vérifiée.

| Source | Usage |
|---|---|
| Train Kaggle, SHA-256 dans `data/processed/provenance.json` | Reconstruction V3 |
| `panel.csv.gz` | Données V3, prêtes à charger |
| `panel_historique.csv.gz` | Audit et comparaisons V2–V3 |
| Fichier Kaggle `test.csv` | Hors évaluation. C’est un fichier sans cible. |
| Test interne V3 | 20 000 observations, 2 500 clients disjoints |

Le parsing numérique, les contrôles de bornes et le retrait des identifiants sont déterministes. Les opérations estimées à partir des données restent dans le pipeline de chaque ajustement. Consulter [le dictionnaire](docs/Dictionnaire.md) et [le guide de préparation](docs/Guide.md).

## Protocole scientifique

```mermaid
flowchart TD
  A["Train Kaggle · 100 000 lignes"] --> B["Projection et contrôles déterministes"]
  B --> C["Séparation stratifiée par client"]
  C --> D["Apprentissage · 10 000 clients"]
  C --> E["Test · 2 500 clients"]
  D --> F["Validation interne à cinq plis"]
  F --> G["Sélection et réajustement"]
  G --> H["Métriques et diagnostics"]
  E --> H
```

### Prétraitement et représentation

- Les valeurs non convertibles et hors domaine deviennent manquantes. Les quantiles extrêmes et les médianes sont appris dans le pli.
- La mise à l’échelle s’applique après imputation et bornage. Le one-hot ignore les modalités jamais observées. Les colonnes constantes sont filtrées.
- Trois ratios décrivent la dette rapportée au revenu annuel, les échéances et l’investissement rapportés au salaire mensuel. Le modèle voit également les composantes brutes.
- Cinq tests statistiques exploratoires utilisent une ligne de janvier par client. Trois tests de Kruskal–Wallis et deux tests du khi-deux couvrent cinq attributs. On rapporte les tailles d’effet et la correction de Benjamini–Hochberg.

### Recherche et calibration

Le F1 macro donne le même poids aux trois classes. Il sélectionne les configurations avant lecture des métriques de test. RandomizedSearchCV explore les espaces larges, avec jusqu’à douze configurations par modèle. GridSearchCV couvre les petites grilles de vote et de lissage. Les cinq valeurs de validation, leur moyenne, leur écart-type population, les paramètres et les temps sont exportés.

Le KNN utilise 3 000 clients d’apprentissage pour le réglage, puis **les 10 000 clients** pour le modèle final. Cette limite rend possible l’étude des distances de Manhattan et euclidienne. Les comparaisons internes avec les autres familles doivent tenir compte de ce support. Pour le vote, les mêmes électeurs d’un pli sont réutilisés lorsqu’on change uniquement les poids. Les temps muraux incluent le coût de validation et peuvent varier avec la charge de la machine.

```mermaid
flowchart LR
  A["Cinq plis clients"] --> B["Marges hors pli"]
  B --> C["Logistique multinomiale"]
  D["SVM réajusté"] --> E["Marges de test"]
  E --> F["Probabilités calibrées"]
  C --> F
```

Le SVM principal conserve un calcul scalable sur tout le train. Une étude séparée compare les **noyaux exacts** et la famille Nyström sur les mêmes 700 clients. La calibration principale utilise des marges hors pli. Chaque marge est calculée sans aucun mois du client cible. Les hyperparamètres sont choisis avant le calcul des marges. Le test de calibration reste complètement séparé.

## Résultats

<!-- BENCHMARK -->

| Modèle | CV initial ± σ | CV réglé ± σ | F1 test | Exactitude | Candidats | Temps global (s) |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.677 ± 0.012 | 0.681 ± 0.014 | 0.668 | 69.2% | 10 | 137.0 |
| XGBoost | 0.665 ± 0.012 | 0.680 ± 0.012 | 0.670 | 69.5% | 8 | 115.5 |
| Gradient Boosting | 0.673 ± 0.009 | 0.680 ± 0.012 | 0.672 | 69.6% | 8 | 167.7 |
| Random Forest | 0.669 ± 0.010 | 0.680 ± 0.009 | 0.675 | 69.1% | 8 | 493.2 |
| Decision Tree | 0.666 ± 0.010 | 0.676 ± 0.012 | 0.667 | 68.9% | 12 | 102.1 |
| Voting | 0.670 ± 0.011 | 0.676 ± 0.010 | 0.668 | 69.3% | 6 | 85.4 |
| CatBoost | 0.660 ± 0.006 | 0.675 ± 0.012 | 0.668 | 69.4% | 8 | 149.1 |
| Extra Trees | 0.658 ± 0.009 | 0.670 ± 0.007 | 0.662 | 67.2% | 8 | 286.5 |
| Logistic Regression | 0.604 ± 0.010 | 0.636 ± 0.007 | 0.634 | 64.0% | 8 | 49.0 |
| KNN | 0.619 ± 0.004 | 0.628 ± 0.004 | 0.633 | 66.2% | 8 | 86.5 |
| SVM | 0.607 ± 0.011 | 0.626 ± 0.008 | 0.614 | 64.7% | 8 | 221.5 |
| Naive Bayes | 0.598 ± 0.007 | 0.599 ± 0.007 | 0.603 | 60.5% | 8 | 38.4 |
| Zero-R | 0.231 ± 0.000 | 0.231 ± 0.000 | 0.231 | 53.2% | 0 | 13.0 |

<!-- END BENCHMARK -->

<!-- V3_DISCUSSION -->

**LightGBM** est retenu par CV (0.681). Il obtient **0.668** en F1 macro et **69.2%** en exactitude sur le test groupé. L’intervalle bootstrap du F1 va de 0.653 à 0.679. La recherche couvre **100 configurations**, hors évaluation initiale.

Pour le SVM, la log-loss passe de 0.818 à 0.750. Le Brier multiclasses passe de 0.479 à 0.453. Ces comparaisons utilisent les mêmes clients de test et les mêmes marges du classifieur ajusté.

<!-- END V3_DISCUSSION -->

Pour une comparaison complète, consulter [le benchmark CSV](results/benchmark.csv), les cinq plis par candidat dans `results/search_*.csv` et [l’étude des noyaux](results/svm_exact_study.csv). Le [rapport final](docs/Rapport_Projet.pdf) détaille les matrices de confusion, la discrimination, l’incertitude et les diagnostics. Le [rapport V2](docs/history/Rapport_MiniProject_V2.pdf) est conservé comme référence historique.

### Comment lire les résultats

- **F1 macro et balanced accuracy** donnent davantage de visibilité aux classes rares. La matrice normalisée par ligne permet de localiser chaque perte de rappel.
- **AUC ROC et AP** mesurent des propriétés du classement. La **log-loss** et le **Brier** interrogent la qualité des probabilités. L’interpolation trapézoïdale de la précision-rappel est également exportée.
- Les **intervalles de test** rééchantillonnent des clients entiers. Les écarts-types de CV sont descriptifs et ne sont pas des intervalles de confiance.
- Les résultats de robustesse tiennent les groupes de test fixes pour le masquage, le bruit et l’ablation. Les scénarios temporels répondent à une autre question, avec ou sans client déjà vu.
- La permutation, le PDP et SHAP décrivent le comportement des modèles. Les perturbations locales ne peuvent pas expliquer ce qui arriverait lors d’une intervention réelle.

## Application Streamlit

| Espace | Pages |
|---|---|
| Overview | Tableau de bord, explorateur, qualité, EDA, statistiques, variables dérivées |
| Experiments | Benchmark, recherche, performance, robustesse, explicabilité, comparaison |
| Tools | Prédiction unitaire, prédiction par lot, rapport et documentation |

L’explorateur filtre par classe et mois, peut isoler une trajectoire client et exporte l’aperçu avec les colonnes choisies. Les pages d’expérience rendent accessibles les candidats et leur coût, les courbes de performance et l’étude de calibration. La prédiction unitaire montre la réaction à quatre remplacements par les médianes d’apprentissage. L’import CSV conserve l’ordre d’entrée et produit un CSV de prédictions.

**Prédiction.** Cliquez sur **Start Credit Assessment** depuis l’accueil ou sur **Credit Score Prediction** sous **Main**. Chargez le profil d’exemple pour une première utilisation, puis exécutez **Analyze Credit Profile**. Les onglets sous les résultats permettent de comparer deux modèles et de télécharger le CSV ou le PDF individuel.

Les quinze pages ont des liens directs dans le menu, et leurs vues réalisées sont dans [docs/screenshots/](docs/screenshots/). Pour la structure frontend et les actions détaillées, consultez le [guide V5](docs/Guide_V5.md).

<!-- SCREENSHOTS -->

![Tableau de bord exécuté dans Chromium](docs/screenshots/01_executive_dashboard.png)

![Analyse de performance dans Streamlit](docs/screenshots/12_performance_analysis.png)

![Prédiction unitaire après soumission du formulaire](docs/screenshots/02_credit_prediction.png)

<!-- END SCREENSHOTS -->

## Installation et reproduction

Python 3.12 recommandé. Ouvrir le dossier `mini-projet-data-mining` après extraction. Cette archive de dépôt ne contient pas le panel local ni les modèles joblib : préparer les données et entraîner/recharger des artefacts de confiance avant les parcours de prédiction.

**Windows, PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-extended.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-extended.txt
python -m streamlit run src/app.py
```

La vérification de livraison a lieu sous Linux. LightGBM peut demander `libgomp1` selon la distribution. Les artefacts sont des fichiers joblib locaux. Charger exclusivement des artefacts de confiance.

**Utilisation immédiate**

Sous Linux, lancez `./setup_linux.sh` puis `./run_app.sh`. Sous Windows, lancez `setup_windows.ps1` dans PowerShell, puis `run_app.bat`. Les deux fichiers de données compressés se trouvent dans `data/processed/`. L’application utilise `panel.csv.gz` et les modèles livrés.

Avec **uv** et une installation Windows neuve :

```powershell
uv venv --python 3.12 --seed .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

**Reproduction scientifique**

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.run_pipeline --output ../creditscore-reproduction
# Acquisition à nouveau depuis Kaggle :
python -m scripts.run_pipeline --from-kaggle --output ../creditscore-depuis-kaggle
# Variante manuelle après téléchargement de train.csv :
python -m scripts.run_pipeline --raw ../train.csv --output ../creditscore-depuis-csv
```

Choisir une sortie neuve, en dehors du projet. Le calcul se déroule dans une copie de travail et la sortie n’apparaît qu’après succès. Les temps dépendent de la machine. L’option sans téléchargement utilise le panel livré. Les anciennes commandes d’entraînement s’arrêtent dans le dossier de la livraison.

**Contrôles**

```bash
python -m pytest -q
python -m scripts.verify_final
python -m scripts.reconcile --check-only
```

Modifier les sources des notebooks dans `notebooks/sources/`. Générer des brouillons avec `python -m scripts.notebooks --generate --output ../brouillons`. Exécuter les carnets via `--execute` ou, lorsque les canaux Jupyter sont indisponibles, via `--in-process`. La sortie de chaque carnet n’est remplacée qu’après son exécution.

**Dépannage.** Avec un message de colonne manquante, vérifier le modèle CSV de la page Batch Prediction. Avec un port occupé, lancer Streamlit avec `--server.port 8502`. Avec une erreur de chargement joblib, vérifier les empreintes et réinstaller les dépendances dans un environnement Python 3.12 propre.

## Organisation du projet

```text
CreditScore_V5/
├── src/                  # Validation des champs, modèles, calibration, app
├── scripts/              # Acquisition, benchmark, diagnostics et rapports
├── configs/              # Graine et paramètres d’expérience
├── notebooks/
│   └── sources/          # Sections éditables, spécifiques à chaque analyse
├── data/processed/       # Deux panneaux réels pseudonymisés et provenance
├── models/               # 13 pipelines et modèles prêts à l’inférence
├── results/              # Métriques V2 et V3, recherches, courbes et diagnostics
├── assets/               # Figures scientifiques et captures Streamlit
├── artifacts/            # Rapport de validation et empreintes des modèles
├── docs/                 # Rapports, barème, guides et dictionnaire
└── tests/                # Contrats, évaluation, calibration et navigation
```

## Parcours des notebooks

| N° | Sujet | Ce que le carnet fait |
|---|---|---|
| 01 | Exploration et qualité | Clés, transitions, valeurs manquantes, distributions et alignement de sources |
| 02 | Prétraitement | Ajustement d’un vrai pli et contrôle des statistiques, du one-hot et des catégories inconnues |
| 03 | Benchmark | Baseline recalculée, classement interne, dispersion, métriques de test et coût |
| 04 | Inférence | Reconstitution de H, cas complets, résidus du khi-deux, tailles d’effet et BH |
| 05 | Variables financières | Calcul des ratios, queues, redondance, stress et ablations |
| 06 | Réglage | Espaces potentiels, configurations réellement évaluées, comparaison par pli |
| 07 | Erreurs et calibration | ROC/PR, fiabilité, Brier et comparaison avec le SVC exact |
| 08 | Robustesse | Masquage reproductible, horizon client, courbe d’apprentissage et écarts par âge |
| 09 | Explicabilité | Inférence, perturbations locales, permutation, PDP et TreeSHAP |

Les carnets s’ouvrent individuellement à la racine ou dans `notebooks/`. Certains réutilisent les artefacts pour afficher les essais longs. Chaque carnet comporte des calculs ou contrôles intermédiaires propres à son sujet.

## Limites

1. La construction des classes par le fournisseur est inconnue. Certains prédicteurs contemporains peuvent refléter le même processus qui fabrique l’étiquette.
2. L’évaluation décrit un panel de huit mois. Les données ne permettent pas de conclure à la généralisation géographique, économique ou temporelle hors de cette période.
3. Le SVC exact à l’échelle de 80 000 lignes reste à exécuter. L'étude contrôlée compare les familles à taille réduite et ne sépare pas toutes les différences entre leurs implémentations.
4. La fiabilité du SVM est mesurée sur un test interne. Elle exige une validation externe avant toute extrapolation. Les mesures par âge restent descriptives.
5. Le réajustement sur le train Kaggle et la recherche élargie changent simultanément. Un écart V2–V3 ne constitue pas une mesure isolée de l’effet du réglage. Le test interne, commun aux deux éditions, n’est pas une validation externe indépendante de l’audit V2.
6. Le document [Matrice de conformité](docs/Matrice_conformite.md) distingue la validation locale, les tâches Git et les vérifications de diffusion restant à charge du groupe.

## Organisation de l’équipe

| Ordre | Code | Responsabilité principale |
|---:|---|---|
| 1 | RSD10 | Chef d'équipe, intégration, documentation et livraison |
| 2 | RSD12 | Application Streamlit, UX, import/export CSV et tests UI |
| 3 | SIAD23 | Pipeline, modélisation, benchmark, calibration et explicabilité |
| 4 | SIAD21 | Qualité des données, EDA et inférence statistique |

Les responsabilités détaillées et l’ordre d’intégration figurent dans [REPARTITION_EQUIPE.md](docs/REPARTITION_EQUIPE.md). Le dépôt et ses contributions individuelles sont à réaliser par l’équipe selon le [cahier des charges](docs/Matrice_conformite.md). Le ZIP est une livraison de travail. Avant une publication Git, vérifier les droits de redistribution du dataset et les règles de confidentialité, puis publier le code, le rapport et la procédure de reconstruction selon le périmètre autorisé.


## Références et documentation

- [Références scientifiques](docs/References.md) · [Guide](docs/Guide.md) · [Model card](docs/Model_Card.md)
- [Audit final et barème](docs/AUDIT_FINAL.md) · [Guide GitHub et licence](docs/Publication_GitHub.md) · [Journal des vérifications](artifacts/Validation.md)
- [Prédictions de test au format CSV compressé](results/test_predictions.csv.gz) · [Métriques par classe](results/per_class.csv)


## Livraison et répartition de l’équipe

- [Rapport scientifique (23 pages)](docs/Rapport_Projet.pdf)
- [Matrice de conformité au retour du professeur](docs/Matrice_conformite.md)
- [Plan de travail et répartition des contributions](docs/REPARTITION_EQUIPE.md)
- [État de livraison et limites connues](docs/ETAT_LIVRAISON.md)
