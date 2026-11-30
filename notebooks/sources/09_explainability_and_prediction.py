# %% [markdown]
# # 09 — Explication locale, importance globale et inférence
# Les méthodes expliquent le comportement d'une fonction apprise. Elles ne démontrent pas la causalité.
# %%
from IPython.display import Image
from src.models import load_model,predict_table
from src.preprocessing import ROOT
bench=csv("benchmark").sort_values("cv_optimized",ascending=False)
train,test=group_split(load_panel())
name=bench.iloc[0].model
model=load_model(name)
# %% [markdown]
# ## Contrat d'entrée
# Les profils n'incluent ni l'identité ni la classe. Le pipeline reçoit les mêmes champs que pendant l'apprentissage.
# %%
profiles=test[FIELDS].head(4).copy()
display(pd.Series(profiles.dtypes.astype(str)).groupby(lambda a: profiles.dtypes[a].kind).size())
# %% [markdown]
# ## Prédictions
# Les colonnes P_ sont définies par l'ordre explicite des classes. Utiliser cet ordre pour partager des sorties.
# %%
out=predict_table(model,profiles)
display(out)
# %% [markdown]
# ## Contrôle simplex
# Chaque ligne de probabilités doit sommer à un. Cette condition arithmétique ne mesure pas la calibration.
# %%
p=out.filter(like="P_")
np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
print(list(p))
# %% [markdown]
# ## Perturbations locales de référence
# On remplace un seul champ par une médiane d'apprentissage. Les autres restent fixes. Le scénario peut créer un profil inhabituel.
# %%
profile=profiles.iloc[[0]]
base=predict_table(model,profile).filter(like="P_").iloc[0]
drivers=["Outstanding_Debt","Interest_Rate","Delay_from_due_date","Annual_Income"]
scenarios=pd.concat([profile.assign(**{f:train[f].median()}) for f in drivers],ignore_index=True)
changes=predict_table(model,scenarios).filter(like="P_").sub(base)
changes.index=drivers
display(changes.round(4))
# %% [markdown]
# ## Signes et amplitude
# Une variation positive indique que la perturbation augmente le score de la classe observée ici.
# %%
changes.P_Poor.sort_values().plot.barh()
plt.axvline(0,color="black");plt.xlabel("Variation du score Poor");plt.show()
# %% [markdown]
# ## Importance par permutation
# La métrique estime la baisse de score lorsque l'information d'un champ est mélangée. Les écarts-types correspondent à des répétitions de permutation.
# %%
perm=csv("permutation").nlargest(9,"mean")
display(perm)
# %% [markdown]
# ## Visualisation
# Une importance proche de zéro peut masquer une redondance avec une autre variable.
# %%
perm.sort_values("mean").plot.barh(x="feature",y="mean",xerr="sd",legend=False)
plt.xlabel("Baisse F1 macro");plt.show()
# %% [markdown]
# ## Comparer à l'impureté
# Les importances internes de Random Forest portent sur les colonnes transformées et dépendent des possibilités de coupure.
# %%
forest=csv("forest_importance")
display(forest.head(10))
# %% [markdown]
# ## Dépendance partielle
# Le PDP moyen $E_{X_{-j}}[f(z,X_{-j})]$ fait varier la dette à travers des profils du jeu de référence.
# %%
pdp=csv("pdp")
display(pdp.head())
# %% [markdown]
# ## Effet global moyen
# Les courbes marginales résultent de combinaisons observées et contrefactuelles. Elles ne sont pas des réponses individuelles.
# %%
pdp.pivot(index="debt",columns="class",values="score").plot()
plt.ylabel("Probabilité moyenne");plt.show()
# %% [markdown]
# ## SHAP à l'échelle globale
# Les valeurs absolues moyennes résument la magnitude pour la classe Poor de Random Forest. Elles perdent le sens de variation.
# %%
display(Image(filename=str(ROOT/"assets/shap_summary.png"),width=720))
# %% [markdown]
# ## Direction des contributions
# Le nuage montre la variabilité des signes et des amplitudes. Les couleurs se réfèrent aux valeurs transformées.
# %%
display(Image(filename=str(ROOT/"assets/shap_beeswarm.png"),width=720))
# %% [markdown]
# ## Décomposition individuelle
# On lit la contribution d'un champ en partant du score de référence jusqu'à celui du profil expliqué. Les champs corrélés partagent l'information.
# %%
display(Image(filename=str(ROOT/"assets/shap_waterfall.png"),width=720))
# %% [markdown]
# ## Conclusion et limites
# Le modèle du benchmark et la forêt documentée par TreeSHAP sont identifiés séparément. Pour une utilisation responsable, contrôler les champs disponibles, la population de référence et la fiabilité des sorties.
# %%
print("Prédiction et permutation :",name,"| SHAP : Random Forest")
