# %% [markdown]
# 01 — Trajectoires mensuelles et structure du panel
# Ce carnet examine les lignes et les clients comme deux unités différentes. Les chiffres de description portent sur l'apprentissage afin de limiter l'exposition au test.
# %%
from src.preprocessing import DATA, MONTHS
train, hold = group_split(load_panel())
# %% [markdown]
# ## Provenance
# Comparer les empreintes avant d'attribuer un changement de résultat au prétraitement.
# %%
import json
display(json.loads((DATA.parent / "provenance.json").read_text()))
# %% [markdown]
# ## Unités et intégrité
# Une ligne représente un client-mois. Une valeur par identifiant ne suffit pas à établir la complétude du calendrier.
# %%
print("Clés répétées :", train.duplicated([GROUP, "Month"]).sum())
display(train.groupby(GROUP).Month.nunique().value_counts().sort_index())
# %% [markdown]
# ## Exposition par mois
# Les fréquences sont ordonnées selon le calendrier plutôt que selon l'alphabet.
# %%
train.Month.value_counts().reindex(MONTHS).plot.bar(title="Observations par mois")
plt.show()
# %% [markdown]
# ## Fréquence de la cible
# La classe majoritaire est le point de repère de Zero-R. La fréquence est calculée par observation.
# %%
display(pd.concat([train[TARGET].value_counts(), train[TARGET].value_counts(normalize=True)], axis=1))
# %% [markdown]
# ## Les classes changent-elles chez un même client ?
# La proportion de clients ayant plusieurs états indique pourquoi une étiquette client unique perd de l'information.
# %%
vary = train.groupby(GROUP)[TARGET].nunique()
display(vary.value_counts().sort_index().to_frame("clients"))
print(f"Clients avec plusieurs classes : {vary.gt(1).mean():.1%}")
# %% [markdown]
# ## Composition mensuelle
# Pour chaque mois, $p_{mk}=n_{mk}/n_m$. Le suivi de la composition ne distingue pas à lui seul une dérive d'un cycle calendaire.
# %%
mix = pd.crosstab(train.Month, train[TARGET], normalize="index").reindex(MONTHS)
display(mix.round(3))
mix.plot.area(stacked=True, ylim=(0, 1))
plt.show()
# %% [markdown]
# ## Transitions adjacentes
# Une transition a un état précédent et un état courant pour le même client. Un saut de mois est exclu.
# %%
order = train.assign(m=train.Month.map({v:i for i,v in enumerate(MONTHS)})).sort_values([GROUP,"m"])
prior = order.groupby(GROUP)
adjacent = order.m.sub(prior.m.shift()).eq(1)
trans = pd.crosstab(prior[TARGET].shift()[adjacent],order.loc[adjacent,TARGET],normalize="index")
display(trans.round(3))
# %% [markdown]
# ## Valeurs manquantes
# Le typage et les contrôles de domaine peuvent rendre manquante une cellule présente dans le CSV. L’audit V3 mesure ce changement sur le fichier entier avant imputation. Le reste de l’exploration travaille sur l’apprentissage.
# %%
q = csv("kaggle_quality", index_col=0)
display(q.assign(ecart=q.semantic_missing_pct-q.observed_missing_pct).sort_values("ecart",ascending=False).head(8))
# %% [markdown]
# ## Absence conditionnelle à la classe
# Les taux peuvent refléter la collecte, le comportement ou les règles du dataset. Ils ne prouvent aucun mécanisme de manque.
# %%
missing = train[FIELDS].isna().groupby(train[TARGET]).mean().T
display(missing.loc[missing.max(axis=1).nlargest(8).index].round(3))
# %% [markdown]
# ## Distribution des montants
# Les centiles décrivent la queue sans renoncer aux lignes extrêmes. Utiliser les quantiles de l'apprentissage pour une fenêtre reproductible.
# %%
debt = train.Outstanding_Debt
display(debt.quantile([0,.25,.5,.75,.95,.99,1]))
debt[debt.le(debt.quantile(.99))].hist(bins=50)
plt.xlabel("Dette"); plt.show()
# %% [markdown]
# ## Dette par classe
# Une différence de médiane peut coexister avec un fort chevauchement. La comparaison descriptive reste au niveau client-mois.
# %%
display(train.groupby(TARGET).Outstanding_Debt.agg(["count","median","mean","std"]))
# %% [markdown]
# ## Corrélation
# Spearman corrèle les rangs. Les valeurs partagées entre groupes ou plusieurs lignes d'un client limitent une interprétation inférentielle.
# %%
cols=["Annual_Income","Monthly_Inhand_Salary","Outstanding_Debt","Interest_Rate","Delay_from_due_date"]
display(train[cols].corr(method="spearman").round(3))
# %% [markdown]
# ## Comparaison à la source historique
# On vérifie l'alignement des clés et ensuite les changements numériques. Les lignes ne sont jamais appariées sur leur position seule.
# %%
hist = load_panel(DATA.with_name("panel_historique.csv.gz"))
comp = train[[GROUP,"Month",TARGET,"Age"]].merge(hist[[GROUP,"Month",TARGET,"Age"]],on=[GROUP,"Month"],suffixes=("_v3","_hist"),validate="one_to_one")
assert comp.Credit_Score_v3.eq(comp.Credit_Score_hist).all()
display(comp[["Age_v3","Age_hist"]].isna().mean())
# %% [markdown]
# ## Synthèse
# Les clés justifient un découpage par client. Une coupe transversale sera utilisée pour les tests. Les différences de qualité avec la copie historique rendent la comparaison V2–V3 descriptive, même sous un découpage identique.
# %%
print("Apprentissage :", len(train), "lignes,", train[GROUP].nunique(), "clients")
# %% [markdown]
# ## Distribution univariée lissée
# Ici la KDE résume la forme de la dette par classe. La fenêtre commune utilise le 99e centile global de l'apprentissage et une densité par classe, afin qu'un groupe majoritaire ne domine pas le tracé par sa taille.
# %%
from scipy.stats import gaussian_kde
observed = train.loc[train.Outstanding_Debt.le(debt.quantile(.99))]
grid = np.linspace(observed.Outstanding_Debt.min(), observed.Outstanding_Debt.max(), 200)
for label, rows in observed.groupby(TARGET):
    values = rows.Outstanding_Debt.sample(min(len(rows), 4000), random_state=42)
    plt.plot(grid, gaussian_kde(values)(grid), label=label)
plt.legend(); plt.xlabel("Dette"); plt.ylabel("Densité"); plt.show()
# %% [markdown]
# ## Bivarié : occupation du crédit et classe
# Le boxplot compare les quartiles conditionnels sans représenter chaque point extrême. Le tableau de quantiles demeure la référence pour les valeurs numériques.
# %%
util = [train.loc[train[TARGET].eq(k), "Credit_Utilization_Ratio"].dropna() for k in LABELS]
plt.boxplot(util, tick_labels=LABELS, showfliers=False); plt.ylabel("Utilisation du crédit"); plt.show()
# %% [markdown]
# ## Catégories et prévalences
# La répartition par catégorie du paiement est normalisée par état de la cible. Les catégories ne forment pas nécessairement une échelle ordonnée.
# %%
ct = pd.crosstab(train[TARGET], train.Payment_of_Min_Amount.fillna("Manquant"), normalize="index")
display(ct.round(3)); ct.plot.bar(stacked=True); plt.ylabel("Part dans la classe"); plt.show()
# %% [markdown]
# ## Multivarié : dette, retard et classe
# Une sous-coupe de janvier conserve une seule mesure par client. Les axes montrent deux prédicteurs simultanés. La couleur indique la classe observée, sans définir de frontière décisionnelle.
# %%
cut = train.loc[train.Month.eq("January")].sample(1500, random_state=42)
for label, rows in cut.groupby(TARGET):
    plt.scatter(rows.Outstanding_Debt, rows.Delay_from_due_date, s=9, alpha=.4, label=label)
plt.legend(); plt.xlabel("Dette"); plt.ylabel("Retard"); plt.show()
# %% [markdown]
# ## Lecture ciblée des anomalies de format
# La part supplémentaire de valeurs manquantes est un effet du nettoyage, pas un taux d'observations personnelles erronées. Les seuils sont documentés et le bornage appris demeure dans les plis.
# %%
delta = (q.semantic_missing_pct - q.observed_missing_pct).sort_values(ascending=False)
display(delta.head(6).rename("hausse en points de pourcentage"))
