# Guide de l’espace V5

## Utilisateur

- Ouvrez **Credit Score Prediction** sous **Main** ou cliquez sur **Start Credit Assessment**. Les catégories sont saisissables ou sélectionnables. Les champs non renseignés sont imputés par le pipeline local. Les valeurs numériques invalides sont signalées.
- Choisissez un des 13 modèles. Utilisez **Load Example Profile** pour charger une combinaison de médianes et de modes, ou **Reset Form** pour vider les champs. Lancez **Analyze Credit Profile**.
- Consultez la distribution des trois classes, la probabilité maximale et les sensibilités. Dans **Comparer**, sélectionnez un autre modèle et lancez la comparaison du même profil. Dans **Exporter**, récupérez le CSV ou le PDF individuel.
- Pour un lot, téléchargez l’exemple ou le schéma CSV. Importez le fichier, vérifiez l’aperçu puis cliquez sur **Traiter le lot**. Le filtre des classes modifie le tableau affiché. L’export conserve le lot complet.
- Dans **Dataset Explorer**, recherchez un identifiant pseudonymisé et filtrez par classe ou mois. Le tableau est paginé et le CSV contient les lignes filtrées, dans les colonnes sélectionnées.
- Les vues d’explication distinguent TreeSHAP sur Random Forest, permutation sur le modèle retenu et sensibilités individuelles au remplacement d’un champ. Il s’agit d’un exercice de classification du score observé.

## Développeur

`src/app.py` résout la route `?page=` puis délègue aux modules sous `src/ui/`. Le registre `NAV` définit les catégories et les quinze routes. `design.py` construit la navigation, les composants HTML et la présentation des figures Plotly. Les couleurs, la grille et les règles responsive résident dans `assets/css/workspace.css`.

`data.py` lit les artefacts expérimentaux et met en cache le panel, les tableaux et les modèles par date de modification. `prediction.py` applique les modèles sauvegardés et leur contrat d’entrée. `analytics.py`, `experiments.py` et `resources.py` se partagent le reste des pages. L’interface utilise des ressources locales et aucun service externe de prédiction.

Playwright est optionnel pour régénérer les captures. Installer Playwright puis son Chromium, lancer Streamlit et exécuter `python -m scripts.browser_v5 http://127.0.0.1:8501/`. Les contrôles Python courants restent dans `pytest`.

## Références visuelles

Les quatre images illustrent respectivement un tableau financier en cartes, une synthèse probabiliste circulaire, un ensemble ROC–confusion–importance et un débogueur séparant entrées et résultats. La V5 transpose ces principes dans le domaine et les métriques réellement disponibles. La jauge mesure la probabilité maximale entre 0 et 100 %, et aucune conversion en score bancaire n’est effectuée.
