# Dictionnaire des données

| Champ | Description et unité | Usage |
|---|---|---|
| ID | Identifiant d’enregistrement | Supprimé |
| Customer_ID | Identifiant de client | Remappé localement, uniquement découpage et bootstrap |
| Month | Mois de l’observation | EDA et diagnostic temporel |
| Name | Nom | Supprimé |
| SSN | Numéro de sécurité sociale | Supprimé |
| Age | Âge en années | 18 à 100, audit par tranches |
| Occupation | Occupation déclarée | One-hot |
| Annual_Income | Revenu annuel, monnaie source | Strictement positif |
| Monthly_Inhand_Salary | Salaire disponible mensuel, monnaie source | Strictement positif |
| Num_Bank_Accounts | Nombre de comptes | Positif ou nul |
| Num_Credit_Card | Nombre de cartes de crédit | Positif ou nul |
| Interest_Rate | Taux d’intérêt, % | 0 à 100 |
| Num_of_Loan | Nombre de prêts | Positif ou nul |
| Type_of_Loan | Liste textuelle de types de prêts | Écartée pour éviter un encodage dépendant de l’ordre des modalités |
| Delay_from_due_date | Retard moyen, jours | Négatif admis pour paiement anticipé |
| Num_of_Delayed_Payment | Nombre de paiements en retard | Positif ou nul |
| Changed_Credit_Limit | Variation de limite, % | Signée |
| Num_Credit_Inquiries | Nombre de demandes de crédit | Positif ou nul |
| Credit_Mix | Catégorie déclarée du portefeuille de crédit | One-hot, potentiel proxy de la cible |
| Outstanding_Debt | Dette restante, monnaie source | Positive ou nulle |
| Credit_Utilization_Ratio | Utilisation du crédit, % | 0 à 100 |
| Credit_History_Age | Ancienneté de crédit | Conversion en mois |
| Payment_of_Min_Amount | Paiement du minimum déclaré | One-hot |
| Total_EMI_per_month | Somme des échéances mensuelles, monnaie source | Positive ou nulle |
| Amount_invested_monthly | Montant investi mensuellement | Positif ou nul |
| Payment_Behaviour | Catégorie de comportement de paiement | One-hot |
| Monthly_Balance | Solde mensuel, monnaie source | Signé |
| Credit_Score | Good, Poor, Standard | Cible contemporaine |
| Debt_to_income | Dette / revenu annuel | Ratio sans dimension |
| EMI_to_salary | Échéances / salaire mensuel | Ratio sans dimension |
| Investment_to_salary | Investissement / salaire mensuel | Ratio sans dimension |
