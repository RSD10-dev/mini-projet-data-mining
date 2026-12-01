# %% [markdown]
# # 05 — Ingénierie financière et ablations
# On étudie la représentation des charges, des flux et du stock de dette avant de mesurer leur contribution prédictive.
# %%
from src.preprocessing import ENGINEERED
train,test=group_split(load_panel())
clean=sanitize(train)
# %% [markdown]
# ## Inventaire des ratios
# Dette/revenu annuel, échéances/salaire mensuel et investissement/salaire mensuel sont sans dimension si les montants sont dans la même monnaie.
# %%
pairs=dict(Debt_to_income=("Outstanding_Debt","Annual_Income"),EMI_to_salary=("Total_EMI_per_month","Monthly_Inhand_Salary"),Investment_to_salary=("Amount_invested_monthly","Monthly_Inhand_Salary"))
display(pd.DataFrame(pairs,index=["numérateur","dénominateur"]).T)
# %% [markdown]
# ## Vérifier l'équation
# Une valeur manquante du dénominateur rend le ratio manquant. Éviter une division par zéro inventant une charge.
# %%
for ratio,(top,bottom) in pairs.items():
    np.testing.assert_allclose(clean[top]/clean[bottom],clean[ratio],equal_nan=True)
# %% [markdown]
# ## Couverture
# Les ratios introduisent une absence si l'une des deux composantes n'est pas observée.
# %%
display(clean[[*ENGINEERED,"Annual_Income","Monthly_Inhand_Salary"]].isna().mean().rename("fraction"))
# %% [markdown]
# ## Queue supérieure
# Les rapports élevées peuvent venir d'un faible dénominateur plutôt que d'une charge absolue élevée.
# %%
display(clean[ENGINEERED].quantile([.01,.25,.5,.75,.95,.99,1]).T)
# %% [markdown]
# ## Distribution de la dette relative
# Une transformation log1p permet de visualiser la distribution sans modifier le pipeline entraîné.
# %%
np.log1p(clean.Debt_to_income.dropna()).hist(bins=40)
plt.xlabel("log(1 + dette/revenu)");plt.show()
# %% [markdown]
# ## Position selon classe
# La médiane et l'intervalle interquartile résistent davantage aux queues.
# %%
display(clean[ENGINEERED].groupby(train[TARGET]).quantile([.25,.5,.75]).round(4))
# %% [markdown]
# ## Redondance
# Une relation de rang avec une composante fait partie de la définition d'un ratio. Ces champs ne sont pas des preuves indépendantes.
# %%
span=["Outstanding_Debt","Annual_Income","Monthly_Inhand_Salary",*ENGINEERED]
display(clean[span].corr(method="spearman").round(3))
# %% [markdown]
# ## Dénominateurs aux extrêmes
# Isoler un centile aide à distinguer un revenu faible d'une dette exceptionnelle.
# %%
threshold=clean.Annual_Income.quantile(.05)
display(clean.groupby(clean.Annual_Income.lt(threshold))[["Outstanding_Debt","Debt_to_income"]].median())
# %% [markdown]
# ## Ratio et poids de l'information manquante
# Le taux de valeurs présentes par classe peut entraîner des écarts de performance après imputation.
# %%
display(clean[ENGINEERED].notna().groupby(train[TARGET]).mean())
# %% [markdown]
# ## Ablation
# Retirer un groupe de variables, réajuster à configuration fixe et comparer sur les mêmes clients isole une différence conditionnelle.
# %%
r=csv("robustness")
ablation=r[r.scenario.str.contains("Ablation|Référence",case=False,regex=True)]
display(ablation)
# %% [markdown]
# ## Importance marginale
# Les ratios ne figurent pas comme colonnes d'entrée permutées. Permuter une composante peut aussi perturber les ratios dérivés.
# %%
imp=csv("permutation")
display(imp[imp.feature.isin({f for pair in pairs.values() for f in pair})].sort_values("mean",ascending=False))
# %% [markdown]
# ## Proxy de jugement
# La distribution de Credit_Mix par classe est une alerte de disponibilité, à vérifier avant tout usage réel.
# %%
display(pd.crosstab(clean.Credit_Mix,train[TARGET],normalize="index").round(3))
# %% [markdown]
# ## Stress test pour la dette
# Ce delta reflète une perturbation multiplicative construite. Il ne présume pas la distribution des erreurs futures.
# %%
display(r[r.scenario.str.contains("dette",case=False)])
# %% [markdown]
# ## Conclusion
# Conserver les ratios lorsque leur coût et leur stabilité sont acceptables. Les effets sur la classification restent spécifiques à la source et à la configuration.
# %%
print("Ratios régénérés :", len(ENGINEERED), "| Clients du test :",test[GROUP].nunique())
