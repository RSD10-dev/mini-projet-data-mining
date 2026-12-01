# %% [markdown]
# # 02 — De la ligne financière à la matrice d'apprentissage
# On inspecte chaque transformation et on vérifie les invariants numériques sur un pli interne.
# %%
from src.preprocessing import CAT, ENGINEERED, FinancialFields, RANGES, pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold
train, _ = group_split(load_panel())
# %% [markdown]
# ## Définir un pli interne
# Le groupe n'est jamais injecté parmi les prédicteurs.
# %%
a,b = next(StratifiedGroupKFold(5,shuffle=True,random_state=43).split(train,train[TARGET],train[GROUP]))
A,B=train.iloc[a],train.iloc[b]
assert set(A[GROUP]).isdisjoint(B[GROUP])
display(pd.Series({"ajustement":len(A),"validation":len(B)}))
# %% [markdown]
# ## Spécification des champs
# Les bornes fixes servent à détecter des valeurs incohérentes et ne dépendent pas des données de validation.
# %%
display(pd.DataFrame.from_dict(RANGES,orient="index",columns=["minimum","maximum"]))
# %% [markdown]
# ## Parsing et ratios
# Le salaire et le revenu doivent être positifs pour former des rapports finis. Une absence est conservée jusqu'à l'imputation.
# %%
raw = A[FIELDS]
semantic=FinancialFields().fit_transform(raw)
display(semantic[ENGINEERED].describe(percentiles=[.01,.5,.99]).T)
# %% [markdown]
# ## Exemple vérifiable
# On suit une ligne réelle dont la dette et le revenu sont présents. Le ratio $D/I$ utilise le revenu annuel.
# %%
row=semantic.dropna(subset=["Debt_to_income"]).iloc[0]
assert np.isclose(row.Outstanding_Debt/row.Annual_Income,row.Debt_to_income)
display(row[["Outstanding_Debt","Annual_Income","Debt_to_income"]])
# %% [markdown]
# ## Ajuster le pipeline dans ce pli
# DummyClassifier permet d'inspecter exactement les mêmes transformations sans attribuer de sens scientifique à son score.
# %%
fitted=pipeline(DummyClassifier()).fit(A[FIELDS],A[TARGET])
columns=fitted[1]
num=columns.named_transformers_["num"]
cat=columns.named_transformers_["cat"]
# %% [markdown]
# ## Médianes d'imputation
# On affiche les médianes ajustées et on mesure le nombre de valeurs imputées, sans utiliser les étiquettes.
# %%
names=list(NUM)+ENGINEERED
display(pd.DataFrame({"mediane":num[0].statistics_,"manques":semantic[names].isna().sum()}).head(14))
# %% [markdown]
# ## Bornage des extrêmes
# La transformation $x'=\min(\max(x,q_{.005}), q_{.995})$ écrase les queues, sans retirer les observations.
# %%
qlo,qhi=num[1].limits_
display(pd.DataFrame({"q005":qlo,"q995":qhi},index=names).loc[["Age","Outstanding_Debt","Debt_to_income"]])
# %% [markdown]
# ## Standardisation
# Le centrage et l'échelle sont estimés sur les valeurs imputées puis bornées. On contrôle le centrage empirique du pli d'ajustement.
# %%
z=num.transform(semantic[names])
print("Écart maximal du centrage :", np.abs(z.mean(axis=0)).max())
display(pd.Series(z.std(axis=0),index=names).head(8))
# %% [markdown]
# ## Catégories
# One-hot construit une colonne par modalité vue. Les valeurs manquantes peuvent former une modalité distincte.
# %%
display(pd.DataFrame({"champ":CAT,"modalites":[len(v) for v in cat[1].categories_]}))
# %% [markdown]
# ## Catégorie future
# Le vecteur nul pour un groupe d'indicatrices signale une catégorie inconnue. La transformation doit garder la même dimension.
# %%
base=B[FIELDS].iloc[:3].copy()
alter=base.assign(Occupation="__categorie_future__")
assert fitted[:-1].transform(base).shape==fitted[:-1].transform(alter).shape
print("Dimension stable :",fitted[:-1].transform(alter).shape[1])
# %% [markdown]
# ## Colonnes constantes
# VarianceThreshold supprime une colonne constante dans le pli. Les noms dépendent de la représentation réellement ajustée.
# %%
names_after=fitted[:-1].get_feature_names_out()
display(pd.Series(names_after).sample(10,random_state=1))
print("Nombre conservé :", fitted[2].get_support().sum())
# %% [markdown]
# ## Validation séparée
# Une moyenne de validation différente de zéro est normale. Recentrer la validation masquerait la différence entre entraînement et déploiement.
# %%
valid_z=num.transform(sanitize(B)[names])
pd.Series(valid_z.mean(axis=0),index=names).sort_values().plot.barh(figsize=(7,6))
plt.title("Moyennes standardisées du pli de validation"); plt.show()
# %% [markdown]
# ## Contrôle de stabilité
# Nous mémorisons la médiane, puis exécutons une transformation avec un montant volontairement élevé. La statistique ne doit pas changer.
# %%
before=num[0].statistics_.copy()
fitted.predict(base.assign(Annual_Income=1e14))
np.testing.assert_array_equal(before,num[0].statistics_)
# %% [markdown]
# ## Synthèse
# Le nettoyage déterministe est compatible avec une exécution préalable. L'imputation, les quantiles, l'échelle, l'encodage et la sélection doivent rester dans chaque pli.
# %%
print("Groupes validation :",B[GROUP].nunique())
