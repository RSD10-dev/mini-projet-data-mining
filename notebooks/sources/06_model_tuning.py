# %% [markdown]
# # 06 — Recherche d'hyperparamètres et budget
# On sépare l'espace théorique, les configurations réellement évaluées, leurs scores et le coût cumulé.
# %%
from sklearn.model_selection import StratifiedGroupKFold, ParameterGrid
from src.search_v3 import SPACES
bench=csv("benchmark")
# %% [markdown]
# ## Définition des plis
# Chaque pli doit préserver la disjonction des clients. Les proportions exactes peuvent varier d'un pli à l'autre.
# %%
train,_=group_split(load_panel())
splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=43).split(train,train[TARGET],train[GROUP]))
for a,b in splits: assert set(train.iloc[a][GROUP]).isdisjoint(train.iloc[b][GROUP])
display(pd.DataFrame([train.iloc[b][TARGET].value_counts(normalize=True) for _,b in splits]).round(4))
# %% [markdown]
# ## Taille des grilles potentielles
# Les distributions logarithmiques représentent des espaces continus. Il est utile de les distinguer des produits cartésiens.
# %%
def size(space):
    options=space if isinstance(space,list) else [space]
    if any(hasattr(v,"rvs") for s in options for v in s.values()): return "continu"
    return len(ParameterGrid(options))
display(pd.DataFrame([(m,size(s)) for m,(_,s) in SPACES.items()],columns=["modèle","taille potentielle"]))
# %% [markdown]
# ## Budget consommé
# Un essai couvre cinq ajustements en CV. Les ajustements du modèle initial et de la calibration sont décomptés séparément.
# %%
display(bench.assign(candidates_x_plis=5*bench.candidates)[["model","search_kind","candidates_x_plis","cv_rows"]])
# %% [markdown]
# ## Lecture d'un journal
# Chaque ligne contient les valeurs exactes, les cinq scores et les temps moyens d'ajustement et de score.
# %%
leader=bench.sort_values("cv_optimized",ascending=False).iloc[0].model
tuning=csv("search_"+leader)
display(tuning[["params","mean_test_score","std_test_score","rank_test_score"]].head(8))
# %% [markdown]
# ## Recalcul des statistiques des plis
# Le score moyen et l'écart-type population sont confrontés à ceux rapportés par scikit-learn.
# %%
foldcols=[f"split{i}_test_score" for i in range(5)]
np.testing.assert_allclose(tuning[foldcols].mean(axis=1),tuning.mean_test_score)
np.testing.assert_allclose(tuning[foldcols].std(ddof=0,axis=1),tuning.std_test_score)
# %% [markdown]
# ## Configurations en tête
# Le rang un correspond au maximum de l'échantillon de candidats. Un rang proche ne démontre pas une différence extérieure.
# %%
leaders=tuning.nsmallest(5,"rank_test_score")
display(leaders[["params",*foldcols]].round(4))
# %% [markdown]
# ## Pli par pli contre l'initial
# Le test final ne résout pas les égalités de sélection. Comparer ici seulement les écarts descriptifs appariés.
# %%
initial=csv("v3_runs/initial_"+leader)
selected=leaders.iloc[0][foldcols].astype(float).to_numpy()
display(pd.DataFrame({"initial":initial.test_score,"réglé":selected,"écart":selected-initial.test_score}).round(4))
# %% [markdown]
# ## Paramètre, score et coût
# La recherche multivariée ne tient pas les autres paramètres constants. Les courbes de cette page sont des balayages observés.
# %%
tuning.plot.scatter(x="mean_fit_time",y="mean_test_score",c="rank_test_score",colormap="viridis")
plt.show()
# %% [markdown]
# ## KNN
# La distance de Manhattan coûte plus cher sur un panel dense. Le même sous-ensemble de clients sert à l'initial et au réglage. Le modèle final est réajusté sur 80 000 lignes.
# %%
knn=csv("search_KNN")
display(knn[["param_kneighborsclassifier__n_neighbors","param_kneighborsclassifier__p","mean_test_score","mean_score_time"]])
# %% [markdown]
# ## Noyaux du SVM
# Un tirage aléatoire global peut déséquilibrer le nombre de candidats par noyau. L'étude exacte complète cette couverture.
# %%
sv=csv("search_SVM")
display(sv.groupby("param_kernelmargin__kernel").mean_test_score.agg(["size","max"]))
# %% [markdown]
# ## Vote à pondération variable
# Les électeurs sont identiques entre deux pondérations du même pli. On peut donc réutiliser les ajustements sans toucher aux prédictions.
# %%
vote=csv("search_Voting")
display(vote[["params","mean_test_score","std_test_score","mean_fit_time"]])
# %% [markdown]
# ## Coût comparé par famille
# Le temps global inclut aussi les transformations, la validation de référence et le réajustement. Les processus tournent en parallèle.
# %%
bench.sort_values("fit_seconds").plot.barh(x="model",y="fit_seconds",legend=False)
plt.xlabel("Secondes murales");plt.show()
# %% [markdown]
# ## Éviter un surclassement artificiel
# Un candidat de référence peut être meilleur que les candidats échantillonnés. Le gain n'est pas garanti par la taille de la grille.
# %%
delta=bench.assign(delta=bench.cv_optimized-bench.cv_initial)
display(delta[["model","delta","cv_initial_std","cv_optimized_std"]].sort_values("delta"))
# %% [markdown]
# ## Conclusion
# Il faut lire les gains avec leur dispersion, la taille de la validation et le coût. Les budgets bornés rendent l'expérience rejouable.
# %%
print("Configurations effectivement évaluées :",int(bench.candidates.sum()))
