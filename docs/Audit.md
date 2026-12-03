# Audit de l’archive initiale

| Élément examiné | Constat | Conséquence et traitement |
|---|---|---|
| README et PROJECT_DESCRIPTION | Définitions et recommandations utiles, mais procédure de reconstruction d’artefacts incomplète | Une commande d’import et une commande d’entraînement reconstruisent les pipelines persistés. |
| Notebook 01 et train_clean.csv | Copie intermédiaire de 100 000 lignes conservant Name et SSN, sans CSV brut dans l’archive | Les identifiants directs sont exclus. L’état original des anomalies reste inconnu sans le CSV brut. |
| Notebook 02 et sept fichiers CSV transformés/étiquettes | train_test_split par ligne, puis traitement appris sur un bloc prétransformé avant la validation du notebook suivant | L’apprentissage et la validation pouvaient partager des clients, et les transformations des plis n’étaient pas isolées. Repartir du panel plutôt que des matrices figées. |
| Notebook 03 et résultats historiques | Validation sur lignes, grille centrée sur la forêt, tableaux de validation déjà calculés | Le nouveau benchmark utilise des clients disjoints, des pipelines par pli et une grille pour chaque modèle réglable. Les chiffres historiques ne sont pas repris. |
| src/preprocessing.py | Statistiques et transformations spécifiques à la saisie mises en œuvre à côté du notebook | Le même objet Pipeline traite entraînement, évaluation et inference. |
| src/models.py et src/app.py | Mélange de métriques historiques, calculs secondaires et entraînements à la demande | Les vues lisent les artefacts documentés. Les prédictions chargent un pipeline enregistré. |
| tests/test_data.py, requirements.txt et dépôt | Test initial vide et absence de rapport PDF dans l’archive reçue | Ajout de tests exécutables, d’une CI, d’un rapport et de ses sources. |
| Historique Git | Une archive instantanée ne contient pas la traçabilité des contributions | Les membres doivent produire leurs propres contributions et revues. |
