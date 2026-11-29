"""Pages de comparaison et d'interprétation des expériences enregistrées."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import MONTHS, ROOT
from src.ui.data import RESULTS, render_table, select_model, table
from src.ui.design import COLORS, kpis, plot, card

METRICS = {"f1_macro":"F1 macro", "accuracy":"Exactitude", "balanced_accuracy":"Exactitude équilibrée",
           "precision_macro":"Précision macro", "recall_macro":"Rappel macro", "roc_auc_ovr":"ROC–AUC macro",
           "average_precision_macro":"Average precision", "log_loss":"Log-loss", "brier_multiclass":"Brier",
           "cv_optimized":"F1 macro CV", "fit_seconds":"Entraînement (s)", "predict_seconds":"Prédiction (s)"}
LOWER = {"log_loss","brier_multiclass","fit_seconds","predict_seconds"}


def winner(bench):
    return bench.sort_values("cv_optimized",ascending=False).iloc[0]


def ranking(rows, metric):
    lower=metric in LOWER
    order=rows.sort_values(metric,ascending=not lower)
    fig=go.Figure(go.Bar(x=order[metric],y=order.model,orientation="h",
                        marker_color=["#245cdb" if name==winner(rows).model else "#8caee5" for name in order.model],
                        hovertemplate="%{y}<br>%{x:.4f}<extra></extra>"))
    fig.update_xaxes(title_text=METRICS[metric])
    return fig


def benchmark(bench):
    best=winner(bench)
    kpis([("Modèles",len(bench),"Familles estimées","layers"),
          ("Retenu par CV",best.model,"F1 macro groupé","check"),
          ("Configurations",bench.candidates.sum(),"Recherche principale","sliders"),
          ("Test interne",f"{best.f1_macro:.3f}","F1 du modèle retenu","pulse")])
    with card():
        metric=st.selectbox("Classer les modèles par",list(METRICS),format_func=METRICS.get)
        plot(ranking(bench,metric),height=370)
        st.caption("Le classement interactif ne change pas le modèle retenu par validation croisée.")
        fields=["model","cv_initial","cv_optimized","cv_optimized_std",*[k for k in METRICS if k!="cv_optimized"]]
        render_table(bench[fields].sort_values(metric,ascending=metric in LOWER))
        st.download_button("Exporter le benchmark",bench.to_csv(index=False),"benchmark.csv","text/csv")


def optimization(bench):
    with card():
        name=select_model(bench)
        row=bench.loc[bench.model.eq(name)].iloc[0]
        kpis([("Initial CV",f"{row.cv_initial:.3f}","F1 macro","pulse"),
              ("Optimisé CV",f"{row.cv_optimized:.3f}","F1 macro","chart"),
              ("Écart-type",f"{row.cv_optimized_std:.3f}","Cinq plis","sliders"),
              ("Configurations",row.candidates,f"{row.fit_seconds:.1f} s au total","layers")])
    search=table("search_"+name)
    if search.empty:
        st.info("Zero‑R n’a pas d’hyperparamètre évalué.")
        return
    scatter,folds,grid=st.tabs(["Gain et coût","Scores par pli","Paramètres"])
    with scatter:
        left,right=st.columns([1.3,1])
        with left,card():
            st.subheader("Score et coût de recherche")
            fig=px.scatter(search,x="mean_fit_time",y="mean_test_score",error_y="std_test_score",
                   color="rank_test_score",hover_data=["params"],
                   labels={"mean_fit_time":"Ajustement moyen (s)","mean_test_score":"F1 macro"})
            fig.add_hline(y=row.cv_initial,line_dash="dash",annotation_text="Référence initiale")
            plot(fig,height=320)
        with right,card():
            st.subheader("Initial et optimisé")
            plot(px.bar(x=["Initial","Optimisé"],y=[row.cv_initial,row.cv_optimized],
                       labels={"x":"Configuration","y":"F1 macro CV"}),height=320)
    with folds:
        scores=search[[f"split{i}_test_score" for i in range(5)]].copy()
        scores.columns=[f"Pli {i+1}" for i in range(5)]
        plot(px.imshow(scores,aspect="auto",color_continuous_scale="Blues",labels={"color":"F1 macro"}),height=340)
        render_table(search[["rank_test_score","mean_test_score","std_test_score",*[
            f"split{i}_test_score" for i in range(5)]]])
    with grid:
        st.write("**Paramètres retenus dans le benchmark**")
        st.code(row.parameters if "parameters" in row.index else str(search.nsmallest(1,"rank_test_score").params.iloc[0]))
        render_table(search.sort_values("rank_test_score"))
    if name=="SVM":
        with card():
            st.subheader("Noyaux exacts et approximés")
            render_table(table("svm_exact_study"))


def curve_chart(models, kind):
    frames=[]
    for name in models:
        curves=table(f"curves_{name}")
        frames.append(curves.loc[curves.curve.eq(kind)].assign(Modèle=name))
    data=pd.concat(frames,ignore_index=True)
    axes={"ROC":("Taux de faux positifs","Rappel"),
          "PR":("Rappel","Précision"),"Calibration":("Probabilité moyenne","Fréquence observée")}
    x,y=axes[kind]
    fig=px.line(data,x="x",y="y",color="class",line_dash="Modèle",render_mode="svg",
                color_discrete_map=COLORS,labels={"x":x,"y":y,"class":"Classe"},markers=kind=="Calibration")
    if kind in {"ROC","Calibration"}:
        fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line={"color":"#98a8ba","dash":"dot"})
    fig.update_xaxes(range=[0,1])
    fig.update_yaxes(range=[0,1])
    return fig


def matrix_chart(name, normalize=True):
    matrix=table(f"confusion_{name}",True)
    if normalize:
        matrix=matrix.div(matrix.sum(axis=1).replace(0,np.nan),axis=0)
    return px.imshow(matrix,text_auto=".2f" if normalize else True,
                     color_continuous_scale=[[0,"#eff6ff"],[1,"#245cdb"]],
                     zmin=0,zmax=1 if normalize else None,
                     labels={"x":"Classe prédite","y":"Classe réelle","color":"Proportion" if normalize else "Effectif"})


def comparison(bench):
    ordered=bench.sort_values("cv_optimized",ascending=False).model.to_list()
    with card():
        names=st.multiselect("Modèles à comparer",ordered,default=ordered[:2],max_selections=4)
    if not names:
        st.info("Sélectionnez au moins un modèle.")
        return
    rows=bench.set_index("model").loc[names].reset_index()
    evidence,curves,confusion=st.tabs(["Métriques et coûts","ROC · PR · calibration","Matrices"])
    with evidence:
        a,b=st.columns(2)
        with a,card():
            metric=st.selectbox("Métrique",list(METRICS),format_func=METRICS.get)
            plot(ranking(rows,metric),height=260)
        with b,card():
            st.subheader("Temps mesurés")
            plot(px.bar(rows,x="model",y=["fit_seconds","predict_seconds"],barmode="group",log_y=True,
                   labels={"value":"Secondes · échelle log.","model":"Modèle","variable":"Étape"}),height=285)
        render_table(rows[["model",*METRICS]])
        delta=rows.set_index("model")[list(METRICS)].sub(rows.iloc[0][list(METRICS)].astype(float))
        with st.expander(f"Écart par rapport à {names[0]}"):
            render_table(delta.rename_axis("Modèle").reset_index())
        st.caption("Un meilleur F1 et une meilleure calibration ne coïncident pas toujours. Les coûts sont des mesures locales et le test est interne.")
    with curves:
        kind=st.selectbox("Courbe",["ROC","PR","Calibration"])
        plot(curve_chart(names,kind),height=420)
    with confusion:
        for index in range(0,len(names),2):
            for col,name in zip(st.columns(2),names[index:index+2]):
                with col,card():
                    st.subheader(name)
                    plot(matrix_chart(name),height=325,key=f"cmp_{name}")


def performance(bench):
    with card():
        a,b,c=st.columns([1,1,1])
        with a:
            name=select_model(bench)
        kind=b.selectbox("Courbe évaluée",["ROC","PR","Calibration"])
        normalize=c.toggle("Normaliser la matrice",value=True)
    row=bench.loc[bench.model.eq(name)].iloc[0]
    kpis([("F1 macro",f"{row.f1_macro:.3f}",f"IC 95 % [{row.f1_ci_low:.3f}, {row.f1_ci_high:.3f}]","pulse"),
          ("Exactitude équilibrée",f"{row.balanced_accuracy:.3f}","Moyenne des rappels","chart"),
          ("ROC–AUC",f"{row.roc_auc_ovr:.3f}","Macro OvR","chart"),
          ("Brier",f"{row.brier_multiclass:.3f}","Erreur des probabilités","check")])
    a,b=st.columns([1,1.12])
    with a,card():
        st.subheader("Matrice de confusion")
        plot(matrix_chart(name,normalize),height=330)
    with b,card():
        st.subheader(kind)
        plot(curve_chart([name],kind),height=330)
    with card():
        st.subheader("Résultats par classe")
        per=table("per_class")
        render_table(per.loc[per.model.eq(name)])
        if name==winner(bench).model:
            render_table(table("errors_Month"))
    if name=="SVM":
        with card():
            st.subheader("Avant et après calibration hors pli")
            render_table(table("svm_calibration"))
            frame=table("svm_calibration_curves")
            plot(px.line(frame[frame.curve.eq("Calibration")&frame["class"].eq("Poor")],
                         x="x",y="y",color="method",markers=True),height=310)


def robustness():
    meta=json.loads((RESULTS/"diagnostics.json").read_text())
    st.caption(f"Modèle diagnostiqué · {meta['model']}  |  Analyse temporelle · {meta['temporal_model']}")
    tabs=st.tabs(["Stress et ablations","Courbe d’apprentissage","Temps et sous-groupes"])
    with tabs[0],card():
        rows=table("robustness")
        st.subheader("Variation du F1 macro")
        fig=px.bar(rows.sort_values("delta"),x="delta",y="scenario",orientation="h")
        fig.update_traces(marker_color=["#cc3c4e" if v<0 else "#087f62" for v in rows.sort_values("delta").delta])
        plot(fig,height=365)
        render_table(rows)
        st.caption("Les scénarios de masquage sont simulés. Les écarts temporels comparent des supports différents.")
    with tabs[1],card():
        rows=table("learning")
        plot(px.line(rows,x="rows",y=["train_f1","validation_f1"],markers=True,
                     labels={"rows":"Lignes utilisées","value":"F1 macro"}),height=370)
        render_table(rows)
    with tabs[2],card():
        a,b=st.columns(2)
        with a:
            monthly=table("errors_Month").set_index("group").reindex(MONTHS).reset_index()
            plot(px.line(monthly,x="group",y=["f1_macro","poor_recall"],markers=True,
                        labels={"group":"Mois","value":"Score"}),height=300)
        with b:
            age=table("errors_age_group")
            plot(px.bar(age,x="group",y="poor_recall",hover_data=["rows","true_poor_rate"],
                        labels={"group":"Tranche d’âge","poor_recall":"Rappel Poor"}),height=300)
        render_table(age)
        st.caption("Comparaisons descriptives. Les écarts ne démontrent ni la présence ni l’absence d’un biais institutionnel.")


def explainability():
    global_tab,shap_tab,pdp_tab=st.tabs(["Attributions globales","TreeSHAP","Dépendance partielle"])
    with global_tab:
        a,b=st.columns(2)
        with a,card():
            st.subheader("Permutation · modèle retenu")
            p=table("permutation").head(12).sort_values("mean")
            plot(px.bar(p,x="mean",y="feature",orientation="h",error_x="sd"),height=390)
            render_table(p.sort_values("mean",ascending=False))
        with b,card():
            st.subheader("Importance interne · Random Forest")
            f=table("forest_importance").head(12)
            plot(px.bar(f.iloc[::-1],x="importance",y="feature",orientation="h"),height=390)
            render_table(f)
    with shap_tab,card():
        option=st.selectbox("Vue TreeSHAP",["Summary","Beeswarm","Waterfall"])
        st.image(str(ROOT/"assets"/f"shap_{option.lower()}.png"))
        st.caption("TreeSHAP pour Random Forest. Le waterfall correspond au profil de référence enregistré dans l’expérience.")
    with pdp_tab,card():
        plot(px.line(table("pdp"),x="debt",y="score",color="class",color_discrete_map=COLORS),
             height=370)
        st.caption("Le PDP est une réponse moyenne du modèle à la variation de la dette. Cette réponse ne démontre pas un effet causal.")
