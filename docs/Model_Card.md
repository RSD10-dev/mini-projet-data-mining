# Model card

**Tâche.** Reproduire la catégorie de score assignée dans une ligne client-mois, pour des clients absents de l’entraînement principal.

**Public prévu.** Étudiants et évaluateurs d’un cours de Data Mining. Le système n’est pas validé pour accorder, rationner, tarifer ou refuser un crédit réel.

**Choix du modèle.** Tri par F1 macro interne, avant consultation du test. Tous les classifieurs sont comparés sur le même test groupé. Consulter results/benchmark.csv pour les performances, la dispersion des scores de recherche et les intervalles bootstrap.

**Population.** Panel reconstruit à partir du train Kaggle, avec copie historique conservée pour audit. Huit mois et trois classes. La construction du score, la représentativité, l’ordre exact de disponibilité des variables et la qualité de la copie historique sont incertains.

**Échecs connus.** Les dérives de collecte, les champs manquants et un niveau de dette hors support réduisent l’interprétabilité. Les catégories rares reçoivent peu de signal. Le SVM V3 utilise une calibration logistique hors pli client, évaluée sur le test interne. Le test temporel couvre seulement juillet et août et conserve la tâche contemporaine.

**Équité.** Les écarts de rappel de Poor et de prévalence entre tranches d’âge servent à un diagnostic descriptif. L’âge et l’occupation sont conservés pour l’expérience. Aucun attribut protégé supplémentaire n’est inféré.

**Explicabilité.** Permutation et dépendance partielle documentent le comportement du modèle. TreeSHAP est calculé sur Random Forest. Les corrélations et attributions ne démontrent pas un mécanisme causal.
