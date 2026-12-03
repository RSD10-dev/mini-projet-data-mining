# %% [markdown]
# # 04 — Inférence sur une coupe par client
# Cette analyse réplique les calculs de rang et de contingence avant de comparer les cinq résultats exportés.
# %%
from scipy.stats import kruskal, chi2_contingency, rankdata, mannwhitneyu
from src.analysis import bh, statistical_tests
train,_=group_split(load_panel())
# %% [markdown]
# ## Échantillon janvier
# Chaque client contribue une fois. Cette coupe n'autorise pas une inférence sur les huit mois traités comme indépendants.
# %%
jan=train.query("Month == 'January'").copy()
assert jan[GROUP].is_unique
display(jan[TARGET].value_counts())
# %% [markdown]
# ## Préparation des cas complets
# La taille analysée dépend de l'attribut. Les pertes peuvent être différentielles selon la cible.
# %%
clean=sanitize(jan).assign(Credit_Score=jan[TARGET])
display(clean[["Outstanding_Debt","Delay_from_due_date","Credit_Utilization_Ratio","Payment_of_Min_Amount","Occupation"]].isna().groupby(clean[TARGET]).sum())
# %% [markdown]
# ## Hypothèses de Kruskal–Wallis
# L'hypothèse nulle est l'égalité des distributions de rang dans les classes. Sous égalité de forme, la lecture peut porter sur la position.
# %%
samples=[clean.loc[clean[TARGET].eq(k),"Outstanding_Debt"].dropna().to_numpy() for k in LABELS]
display(pd.DataFrame({"classe":LABELS,"n":list(map(len,samples)),"médiane":[np.median(v) for v in samples]}))
# %% [markdown]
# ## Reconstruire la statistique
# $H = [12/(n(n+1))]\sum_j R_j^2/n_j - 3(n+1)$. On divise par le facteur correctif des ex æquo.
# %%
x=np.concatenate(samples); n=len(x); ns=np.array(list(map(len,samples)))
ranks=np.split(rankdata(x),np.cumsum(ns)[:-1])
h=12/(n*(n+1))*sum(r.sum()**2/m for r,m in zip(ranks,ns))-3*(n+1)
ties=np.unique(x,return_counts=True)[1].astype(float)
h/=1-(ties**3-ties).sum()/(n**3-n)
assert np.isclose(h,kruskal(*samples).statistic)
print("H =",h)
# %% [markdown]
# ## Taille d'effet de rang
# L'estimation $\eta_H^2=\max(0,(H-k+1)/(n-k))$ contextualise les p-values très faibles en grand échantillon.
# %%
print("Eta carré :",max(0,(h-2)/(n-3)))
plt.boxplot(samples,showfliers=False,tick_labels=LABELS)
plt.ylabel("Dette restante"); plt.show()
# %% [markdown]
# ## Comparaison exploratoire de deux classes
# U normalisé mesure une probabilité de dominance avec demi-poids des égalités. Cette analyse post-hoc est descriptive et hors de la famille confirmatoire.
# %%
u=mannwhitneyu(samples[LABELS.index("Good")],samples[LABELS.index("Poor")]).statistic
print("Dominance Good face à Poor :",u/(len(samples[LABELS.index("Good")])*len(samples[LABELS.index("Poor")])))
# %% [markdown]
# ## Hypothèse du khi-deux
# L'hypothèse nulle est l'indépendance classe–modalité sur les cas complets. L'espérance est le produit des marges divisé par le total.
# %%
observed=pd.crosstab(clean.Payment_of_Min_Amount,clean[TARGET])
display(observed)
# %% [markdown]
# ## Effectifs attendus et conditions
# Les petits effectifs attendus peuvent invalider l'approximation asymptotique.
# %%
chi,p,df,e=chi2_contingency(observed)
display(pd.DataFrame(e,index=observed.index,columns=observed.columns))
print("Minimum",e.min(),"ddl",df)
# %% [markdown]
# ## Localiser l'écart à l'indépendance
# Les résidus de Pearson $(O-E)/\sqrt E$ montrent le sens de l'écart. Ils sont corrélés et interprétés descriptivement.
# %%
residuals=(observed-e)/np.sqrt(e)
display(residuals.round(2))
plt.imshow(residuals,cmap="RdBu_r"); plt.colorbar(); plt.xticks(range(len(observed.columns)),observed.columns)
plt.yticks(range(len(observed.index)),observed.index); plt.show()
# %% [markdown]
# ## Mesurer l'association
# Le V de Cramér est ici mesuré sur trois classes. Un taux de rejet élevé peut coexister avec une taille d'effet faible.
# %%
print("V =",np.sqrt(chi/(observed.to_numpy().sum()*(min(observed.shape)-1))))
# %% [markdown]
# ## Recalcul des quatre familles de tests (23 analyses)
# Le regroupement des modalités rares est préspécifié dans le code et le minimum d'effectif attendu est conservé.
# %%
computed=statistical_tests(train)
display(computed[["feature","test","n","effect","min_expected"]])
# %% [markdown]
# ## Correction de Benjamini–Hochberg
# Les p-values ajustées dépendent du rang et subissent un minimum cumulé à droite. Un zéro numérique exprime un sous-flux de représentation.
# %%
valid=computed.p.notna()
assert np.allclose(bh(computed.loc[valid,"p"]),computed.loc[valid,"p_bh"])
display(computed[["feature","p","p_bh","decision_fdr_05"]])
# %% [markdown]
# ## Concordance avec les artefacts
# Une différence à ce stade signale typiquement un changement de source ou de filtre.
# %%
stored=csv("statistics").set_index("feature")
np.testing.assert_allclose(computed.set_index("feature").loc[stored.index,"effect"],stored.effect)
# %% [markdown]
# ## Conclusion
# Une association n'établit ni l'effet d'une intervention ni la disponibilité du champ au moment de la prédiction. Les cas complets peuvent former une population sélectionnée.
# %%
display(computed.loc[computed.test.eq("Kruskal-Wallis")].sort_values("effect",ascending=False)[["feature","effect"]])
# %% [markdown]
# ## Degrés de liberté et portée
# Pour Kruskal–Wallis, les degrés de liberté valent le nombre de classes moins un. Pour la contingence, ils valent le produit des nombres de lignes et colonnes diminués de un.
# %%
display(computed[["feature","n","df","statistic","p_bh","effect"]])
