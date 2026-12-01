# %% [markdown]
# # 07 — Erreurs, fiabilité et noyaux SVM
# On distingue les erreurs de classe, le classement des profils et la qualité des probabilités.
# %%
from sklearn.metrics import log_loss
from src.models import load_model
bench=csv("benchmark").sort_values("cv_optimized",ascending=False)
leader=bench.iloc[0].model
# %% [markdown]
# ## Matrice brute
# Les effectifs sur la diagonale sont les prédictions correctes. Les coûts métier des erreurs ne sont pas définis ici.
# %%
cm=csv("confusion_"+leader,index_col=0)
display(cm)
# %% [markdown]
# ## Matrice conditionnelle
# $P(\hat Y=j\mid Y=i)$ est estimée par une normalisation ligne. La diagonale est le rappel.
# %%
normalized=cm.div(cm.sum(axis=1),axis=0)
display(normalized.round(3))
# %% [markdown]
# ## Précision et F1 manuels
# La précision utilise les colonnes. Les performances négatives et positives sont toutes pondérées également dans le F1 macro.
# %%
d=np.diag(cm)
rec=d/cm.sum(axis=1).to_numpy(); prec=d/cm.sum(axis=0).to_numpy()
f=np.divide(2*rec*prec,rec+prec,out=np.zeros_like(rec),where=rec+prec>0)
display(pd.DataFrame({"rappel":rec,"précision":prec,"F1":f},index=cm.index))
assert np.isclose(f.mean(),bench.iloc[0].f1_macro)
# %% [markdown]
# ## ROC
# Les points sont exportés à résolution réduite pour la figure. La métrique officielle est calculée à partir de tous les seuils.
# %%
curves=csv("curves_"+leader)
for label,c in curves[curves.curve.eq("ROC")].groupby("class"): plt.plot(c.x,c.y,label=label)
plt.plot([0,1],[0,1],"k--");plt.legend();plt.xlabel("Faux positifs");plt.ylabel("Vrais positifs");plt.show()
# %% [markdown]
# ## Précision-rappel
# Le niveau de référence sans discrimination est lié à la prévalence de la classe.
# %%
for label,c in curves[curves.curve.eq("PR")].groupby("class"): plt.plot(c.x,c.y,label=label)
plt.legend();plt.xlabel("Rappel");plt.ylabel("Précision");plt.show()
# %% [markdown]
# ## Entropie croisée
# $\ell=-n^{-1}\sum_i\log p_{i,y_i}$. Une prédiction confiante et fausse coûte davantage.
# %%
_,test=group_split(load_panel())
model=load_model(leader)
prob=model.predict_proba(test[FIELDS])
print("Log-loss recalculée :",log_loss(test[TARGET],prob,labels=model.classes_))
# %% [markdown]
# ## Brier multiclasses
# Le Brier compare le vecteur des probabilités à l'indicatrice. Il est ici sommé sur les classes avant moyenne.
# %%
one=np.column_stack([test[TARGET].eq(k) for k in model.classes_])
print("Brier :",np.mean(np.square(prob-one).sum(axis=1)))
# %% [markdown]
# ## Fiabilité par intervalles
# Comparer la fréquence empirique au score annoncé dans des intervalles fixes. Les classes et les intervalles n'ont pas tous le même support.
# %%
j=list(model.classes_).index("Poor")
frame=pd.DataFrame({"p":prob[:,j],"y":one[:,j]})
display(frame.groupby(pd.cut(frame.p,np.linspace(0,1,11),include_lowest=True),observed=True).agg(n=("p","size"),prédit=("p","mean"),observé=("y","mean")))
# %% [markdown]
# ## Calibration groupée du SVM
# Chaque vecteur de marges d'apprentissage vient d'un ajustement qui exclut tous les mois du client correspondant. Une logistique multinomiale apprend la carte marge → probabilité.
# %%
cal=csv("svm_calibration")
display(cal)
# %% [markdown]
# ## Diagramme de fiabilité du SVM
# Sur le test, on compare l'ancien softmax des marges à la calibration. La position des points renseigne sur la confiance.
# %%
sc=csv("svm_calibration_curves")
sc=sc[sc.curve.eq("Calibration") & sc["class"].eq("Poor")]
for method,rows in sc.groupby("method"): plt.plot(rows.x,rows.y,"o-",label=method)
plt.plot([0,1],[0,1],"k--");plt.legend();plt.xlabel("Probabilité Poor");plt.ylabel("Fréquence observée");plt.show()
# %% [markdown]
# ## Comparaison exacte sur budget commun
# SVC libsvm ajuste des noyaux exacts. Le modèle linéaire de KernelMargin diffère aussi par sa perte et sa réduction multiclasse.
# %%
study=csv("svm_exact_study")
display(study[["family","kernel","n_train","cv","cv_std","test_f1","median_fit_seconds"]])
# %% [markdown]
# ## Effet sur les classes prédites
# Une calibration multinomiale peut changer l'argmax. Un gain de log-loss ne garantit donc pas un gain de F1.
# %%
sv=load_model("SVM")
x=test[FIELDS]
changed=(sv.predict(x)!=sv.base.predict(x)).mean()
print(f"Part des classes modifiées par la calibration : {changed:.2%}")
# %% [markdown]
# ## Limite de sélection des marges
# Les hyperparamètres ont été fixés sur l'apprentissage avant le recalcul des marges hors pli. Cela ne suffit pas à fournir un score interne indépendant pour le système calibré. L'évaluation de la calibration repose sur le test client séparé.
# %%
print("Écart de log-loss calibré moins softmax :",cal.log_loss.iloc[1]-cal.log_loss.iloc[0])
# %% [markdown]
# ## Conclusion
# La mesure de fiabilité sur ce panel ne valide aucune décision de crédit. Une étude future devrait répéter le protocole sur une autre fenêtre et vérifier la stabilité des probabilités.
# %%
display(bench.loc[bench.model.eq("SVM"),["f1_macro","log_loss","cv_optimized"]])
# %% [markdown]
# ## Vérification finale du Brier et des métriques par classe
# Le Brier est compris entre 0 et 2 pour chaque ligne de ce problème multiclasse. Il peut favoriser un estimateur bien calibré sans améliorer sa précision de classe. Les sorties par classe retiennent les effectifs pour situer les déséquilibres.
# %%
np.testing.assert_allclose(np.mean(np.square(prob-one).sum(axis=1)), bench.iloc[0].brier_multiclass)
display(csv("per_class").query("model == @leader"))
