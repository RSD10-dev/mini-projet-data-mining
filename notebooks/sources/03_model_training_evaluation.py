# %% [markdown]
# # 03 — Benchmark et choix du modèle
# L'objectif est de choisir le modèle à partir de la validation interne. Les scores de test sont une évaluation externe commune après choix.
# %%
bench=csv("benchmark").sort_values("cv_optimized",ascending=False).reset_index(drop=True)
# %% [markdown]
# ## Taille des partitions et disjonction
# L'intersection des identifiants doit être vide même lorsque les prévalences sont proches.
# %%
train,test=group_split(load_panel())
assert set(train[GROUP]).isdisjoint(test[GROUP])
display(pd.DataFrame({"lignes":[len(train),len(test)],"clients":[train[GROUP].nunique(),test[GROUP].nunique()]},index=["train","test"]))
# %% [markdown]
# ## Baseline
# Zero-R prédit la classe majoritaire. Pour la classe majoritaire de fréquence $p$, $F_1=2p/(1+p)$, et les autres F1 sont nuls.
# %%
zero=bench.loc[bench.model.eq("Zero-R")].iloc[0]
p=test[TARGET].value_counts(normalize=True).iat[0]
assert np.isclose(zero.f1_macro,2*p/(1+p)/3)
display(zero[["accuracy","f1_macro","balanced_accuracy"]])
# %% [markdown]
# ## Classement interne
# Les comparaisons entre familles se font sur les validations groupées. Le budget de KNN correspond à moins de clients, à signaler lors du classement.
# %%
display(bench[["model","cv_rows","cv_initial","cv_optimized","cv_optimized_std","candidates"]])
# %% [markdown]
# ## Dispersion des plis
# Les barres montrent un écart-type descriptif. Les plis partagent des données d'ajustement.
# %%
t=bench.sort_values("cv_optimized")
plt.errorbar(t.cv_optimized,t.model,xerr=t.cv_optimized_std,fmt="o")
plt.xlabel("F1 macro interne ± écart-type"); plt.show()
# %% [markdown]
# ## Effet de la recherche
# Le gain sur le même plan d'évaluation est une mesure de sélection, sujette à optimisme. Le test reste séparé.
# %%
display(bench.assign(gain=bench.cv_optimized-bench.cv_initial)[["model","gain","candidates"]].sort_values("gain",ascending=False))
# %% [markdown]
# ## Scores de test
# F1 macro donne le même poids aux classes. Accuracy donne le même poids aux lignes.
# %%
display(bench[["model","f1_macro","accuracy","balanced_accuracy","mcc"]].round(4))
# %% [markdown]
# ## Discrimination probabiliste
# AUC ROC compare les rangs. Les aires PR dépendent de la prévalence et l'AP traite différemment les ex æquo.
# %%
display(bench[["model","roc_auc_ovr","average_precision_macro","pr_auc_macro","log_loss"]].round(4))
# %% [markdown]
# ## Relation précision-rappel
# Les moyennes macro des deux composantes renseignent sur des déséquilibres que le score harmonique condense.
# %%
ax=bench.plot.scatter(x="precision_macro",y="recall_macro")
for r in bench.head(4).itertuples(): ax.annotate(r.model,(r.precision_macro,r.recall_macro))
plt.show()
# %% [markdown]
# ## Incertitude groupée
# Les intervalles bootstrap de test resélectionnent des clients entiers. Ils restent conditionnels au modèle déjà ajusté.
# %%
lo=bench.f1_macro-bench.f1_ci_low
hi=bench.f1_ci_high-bench.f1_macro
plt.errorbar(bench.f1_macro,bench.model,xerr=np.maximum([lo,hi],0),fmt=".")
plt.xlabel("F1 macro test · intervalle par clients"); plt.show()
# %% [markdown]
# ## Coût
# Les temps d'utilisation se mesurent sur la machine d'exécution et ne constituent pas une garantie de latence.
# %%
display(bench[["model","fit_seconds","refit_seconds","predict_seconds"]].sort_values("fit_seconds",ascending=False))
# %% [markdown]
# ## Comparaison entre éditions
# Les partitions client–mois sont alignées mais la source et la recherche ont changé. Le delta ne mesure pas l'effet causal du réglage.
# %%
old=csv("history/benchmark_v2")[["model","f1_macro"]]
paired=bench[["model","f1_macro"]].merge(old,on="model",suffixes=("_v3","_v2"))
display(paired.assign(delta=paired.f1_macro_v3-paired.f1_macro_v2).round(4))
# %% [markdown]
# ## Écart apprentissage-test
# Un écart positif suggère un problème possible de généralisation. Il peut aussi dépendre du choix des observations ou de la capacité du modèle.
# %%
display(bench.assign(gap=bench.train_f1-bench.f1_macro)[["model","gap"]].sort_values("gap",ascending=False))
# %% [markdown]
# ## Modèle retenu
# Ce choix est déclenché par la CV. L'ordre du test resterait inutilisé pour décider.
# %%
best=bench.iloc[0]
print(f"{best.model} : CV {best.cv_optimized:.4f}, test {best.f1_macro:.4f}.")
# %% [markdown]
# ## Conclusion
# Si deux configurations sont proches au regard de la dispersion, consulter leurs coûts, leurs rappels par classe et leurs courbes de calibration avant de défendre un choix de projet.
# %%
display(bench.head(3)[["model","cv_optimized","cv_optimized_std","predict_seconds"]])
# %% [markdown]
# ## Rejouer un classifieur sans artefact
# Cette expérience pédagogique utilise 1 000 clients de l'apprentissage, choisis par graine. Elle montre le chemin complet de fit et score dans cinq plis. Ses valeurs ne sont pas les scores du benchmark V3.
# %%
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from src.preprocessing import pipeline
chosen=train[GROUP].drop_duplicates().sample(1000,random_state=23)
demo=train[train[GROUP].isin(chosen)]
folds=StratifiedGroupKFold(5,shuffle=True,random_state=43)
res=cross_validate(pipeline(DecisionTreeClassifier(max_depth=10,random_state=42)),
                   demo[FIELDS],demo[TARGET],groups=demo[GROUP],cv=folds,
                   scoring={"F1 macro":"f1_macro","rappel macro":"balanced_accuracy"})
display(pd.DataFrame(res))
# %% [markdown]
# ## Examiner l'effet du budget du carnet
# Une variation par rapport au grand benchmark peut venir du nombre et de la composition des groupes. Ce contrôle valide le protocole d'apprentissage en isolation sur des données réelles.
# %%
print(len(demo),"lignes pour la reprise pédagogique.", "Moyenne F1 :", np.mean(res["test_F1 macro"]))
