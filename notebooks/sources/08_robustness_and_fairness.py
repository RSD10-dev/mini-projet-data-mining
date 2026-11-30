# %% [markdown]
# # 08 — Robustesse, sous-populations et fenêtre temporelle
# Les stress tests imposent des perturbations contrôlées. Les sous-populations sont des diagnostics descriptifs.
# %%
from sklearn.metrics import f1_score
from src.models import load_model
from src.preprocessing import MONTHS
bench=csv("benchmark").sort_values("cv_optimized",ascending=False)
train,test=group_split(load_panel())
# %% [markdown]
# ## Référence de test
# La comparaison pertinente emploie les mêmes clients et la même métrique.
# %%
model=load_model(bench.iloc[0].model)
pred=model.predict(test[FIELDS])
score=f1_score(test[TARGET],pred,average="macro")
print(bench.iloc[0].model,score)
# %% [markdown]
# ## Reproduire un stress léger
# La perturbation du carnet masque un seul champ. Elle complète le scénario standard à trois champs.
# %%
rng=np.random.default_rng(707)
x=test[FIELDS].copy()
masked=rng.random(len(x))<.1
x.loc[masked,"Outstanding_Debt"]=np.nan
print("Référence :",score,"| Dette masquée :",f1_score(test[TARGET],model.predict(x),average="macro"))
# %% [markdown]
# ## Comparaison des scénarios standard
# $\Delta=F_{1,scénario}-F_{1,référence}$. Pour les lignes temporelles, plusieurs facteurs varient en même temps.
# %%
rob=csv("robustness")
display(rob)
# %% [markdown]
# ## Sensibilité au taux
# Une simulation de manque indépendant ne représente pas un dispositif qui omettrait préférentiellement un type de client.
# %%
masking=rob[rob.scenario.str.contains("Masquage")]
if len(masking):
    masking.plot.barh(x="scenario",y="delta",legend=False,figsize=(8,2.8));plt.axvline(0,color="black");plt.show()
# %% [markdown]
# ## Changement dans les mois du test
# La composition et le rappel peuvent dériver ensemble. Les clients reviennent à plusieurs mois.
# %%
monthly=csv("errors_Month").set_index("group").reindex(MONTHS)
display(monthly[["rows","f1_macro","poor_recall","true_poor_rate"]].round(3))
# %% [markdown]
# ## Tendances observées
# Une courbe descriptive aide à situer un mois difficile sans traiter les points comme indépendants.
# %%
monthly[["f1_macro","poor_recall","true_poor_rate"]].plot(marker="o",ylim=(0,1))
plt.xticks(rotation=25);plt.show()
# %% [markdown]
# ## Horizon
# Les modèles de stress temporel sont ajustés sans juillet–août. Les deux tests diffèrent selon l'exposition antérieure du client.
# %%
display(rob[rob.scenario.str.contains("juil|août",case=False,regex=True)])
# %% [markdown]
# ## Contrôles avant l'expérience temporelle
# Les groupes utilisés pour la variante inédite sont disjoints des groupes d'ajustement. La variante déjà vue fait le choix inverse.
# %%
past=train[train.Month.isin(MONTHS[:6])]
future_new=test[test.Month.isin(MONTHS[6:])]
future_seen=train[train.Month.isin(MONTHS[6:])]
assert set(past[GROUP]).isdisjoint(future_new[GROUP]) and set(future_seen[GROUP]).issubset(past[GROUP])
display(pd.Series({"passé":len(past),"futur inédit":len(future_new),"futur déjà vu":len(future_seen)}))
# %% [markdown]
# ## Rappel de Poor par âge
# Le dénominateur du rappel est le nombre de vrais Poor. Les effectifs totaux et les prévalences aident à interpréter les différences.
# %%
age=csv("errors_age_group")
display(age[["group","rows","poor_recall","true_poor_rate","f1_macro"]].round(3))
# %% [markdown]
# ## Coût d'échantillonnage
# La courbe d'apprentissage utilise des tailles emboîtées de groupes. Une baisse de l'écart n'implique pas un plateau global.
# %%
learn=csv("learning")
learn.plot(x="rows",y=["train_f1","validation_f1"],marker="o")
plt.show()
# %% [markdown]
# ## Quantifier l'écart train-validation
# L'écart est une mesure descriptive du plan actuel, dont les fractions partagent des observations.
# %%
display(learn.assign(gap=learn.train_f1-learn.validation_f1).round(4))
# %% [markdown]
# ## Vérifier le dénominateur temporel
# Les 2 500 clients de test reviennent à chaque mois. Cela rend trompeur un intervalle par lignes indépendantes.
# %%
display(test.groupby("Month")[GROUP].nunique().reindex(MONTHS))
# %% [markdown]
# ## Limites d'équité
# Les classes et l'âge ne suffisent pas à évaluer des disparités de décision. Le risque réel, la géographie et les décisions humaines ne sont pas observés.
# %%
print("Écart max-min du rappel Poor :",age.poor_recall.max()-age.poor_recall.min())
# %% [markdown]
# ## Conclusion
# La sensibilité observée est conditionnelle aux perturbations retenues. Vérifier la qualité des champs à l'entrée constitue une action distincte du choix du modèle.
# %%
display(rob.nsmallest(3,"f1_macro")[["scenario","f1_macro"]])
