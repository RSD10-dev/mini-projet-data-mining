"""Exploration du panel et qualité des données."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

from src.preprocessing import CAT, DATA, ENGINEERED, FIELDS, GROUP, LABELS, MONTHS, NUM, TARGET, sanitize
from src.ui.data import render_table, table
from src.ui.design import COLORS, donut, hero, kpis, plot, card


def cash(value):
    return f"{value:,.0f}".replace(",", " ")


def filters(data):
    a,b=st.columns(2)
    labels=a.multiselect("Classes",LABELS,LABELS)
    months=b.multiselect("Mois",MONTHS,MONTHS)
    return data.loc[data[TARGET].isin(labels)&data.Month.isin(months)]


def dashboard(data,bench):
    hero()
    cards=[("Observations",cash(len(data)),"Panel mensuel","table"),
           ("Clients",cash(data[GROUP].nunique()),"Groupes distincts","layers"),
           ("Variables",len(FIELDS),"Champs du pipeline","sliders"),
           ("Modèles évalués",len(bench),"Benchmark supervisé","grid")]
    if not bench.empty:
        best=bench.sort_values("cv_optimized",ascending=False).iloc[0]
        cards.extend([("Modèle retenu",best.model,"Sélection par validation croisée","check"),
                      ("F1 macro CV",f"{best.cv_optimized:.3f}","Cinq plis groupés","pulse"),
                      ("Exactitude",f"{best.accuracy:.1%}","Test interne par client","chart"),
                      ("ROC–AUC",f"{best.roc_auc_ovr:.3f}","Macro, un contre tous","chart")])
    kpis(cards)
    a,b,c=st.columns([1,1.15,1.15],gap="small")
    with a,card():
        st.subheader("Répartition des scores")
        plot(donut(data[TARGET].value_counts(),"Lignes"),height=225)
    with b,card():
        st.subheader("Revenu annuel")
        s=data.Annual_Income.dropna()
        plot(px.histogram(s[s.le(s.quantile(.99))],nbins=32,labels={"value":"Revenu"}),height=225)
        st.caption("Tracé limité au 99e centile.")
    with c,card():
        st.subheader("Dette par classe")
        by=data.groupby(TARGET).Outstanding_Debt.median().sort_values()
        plot(go.Figure(go.Bar(x=by.values,y=by.index,orientation="h",marker_color=[COLORS[k] for k in by.index],
            hovertemplate="%{y} · %{x:,.0f}<extra></extra>")),height=225)
        st.caption("Médianes descriptives du panel.")
    a,b=st.columns(2)
    with a,card():
        st.subheader("Validation croisée · F1 macro")
        if not bench.empty:
            rows=bench.nlargest(6,"cv_optimized").sort_values("cv_optimized")
            plot(px.bar(rows,x="cv_optimized",y="model",orientation="h",error_x="cv_optimized_std",
                  labels={"cv_optimized":"F1 macro CV","model":"Modèle"}),height=225)
    with b,card():
        st.subheader("Variables les plus influentes")
        importance=table("permutation").head(6).sort_values("mean")
        plot(px.bar(importance,x="mean",y="feature",orientation="h",error_x="sd",
                 labels={"mean":"Baisse moyenne de F1","feature":"Variable"}),height=225)
    quality=table("kaggle_quality",True)
    with card():
        st.subheader("Résumé scientifique")
        st.write(f"Complétude des champs de modélisation : **{1-data[FIELDS].isna().mean().mean():.1%}**. "
                 "Le test est interne et ses clients sont distincts de l’apprentissage. "
                 "Les catégories reproduisent un score observé et ne prédisent pas un défaut futur.")
        if not quality.empty:
            st.caption(f"Plus fort taux d’absence après contrôles : {quality.semantic_missing_pct.idxmax()} "
                       f"({quality.semantic_missing_pct.max():.1f} %).")


def explorer(data):
    with card():
        s=filters(data)
        a,b,c=st.columns([1,1,1])
        query=a.text_input("Identifiant pseudonymisé",placeholder="Recherche partielle…").strip().upper()
        sort=b.selectbox("Trier par",[GROUP,"Month",TARGET,"Annual_Income","Outstanding_Debt"])
        descending=c.toggle("Ordre décroissant")
        if query:
            s=s.loc[s[GROUP].str.contains(query,regex=False)]
        fields=st.multiselect("Colonnes affichées",[GROUP,"Month",TARGET,*FIELDS],
                              [GROUP,"Month",TARGET,"Age","Annual_Income","Outstanding_Debt","Interest_Rate"])
    kpis([("Lignes filtrées",cash(len(s)),"Sélection actuelle","table"),
          ("Clients",cash(s[GROUP].nunique()),"Identifiants distincts","layers"),
          ("Colonnes visibles",len(fields),"Configuration du tableau","sliders"),
          ("Cellules manquantes",cash(s[FIELDS].isna().sum().sum()),"Champs de modélisation","check")])
    if s.empty or not fields:
        st.info("Élargissez les filtres ou sélectionnez au moins une colonne.")
        return
    with card():
        a,b=st.columns(2)
        per=a.selectbox("Lignes par page",[25,50,100,250],index=1)
        last=max(1,(len(s)+per-1)//per)
        page=b.number_input("Page",1,last,1)
        shown=s.sort_values(sort,ascending=not descending,kind="stable")[fields]
        render_table(shown.iloc[(page-1)*per:page*per],height=430)
        st.caption(f"Page {page} sur {last} · {len(shown):,} lignes filtrées.")
        st.download_button("Exporter les lignes filtrées",shown.to_csv(index=False),"panel_filtre.csv","text/csv")
    summary,charts=st.tabs(["Variables et statistiques","Profil filtré"])
    with summary:
        render_table(s[fields].dtypes.astype(str).rename("Type").to_frame()
            .join(s[fields].isna().sum().rename("Valeurs manquantes")).rename_axis("Variable").reset_index())
        numeric=[f for f in fields if f in NUM]
        if numeric:
            render_table(s[numeric].describe().T.rename_axis("Variable").reset_index())
    with charts:
        plot(donut(s[TARGET].value_counts(),"Sélection"),height=260)


def quality(data):
    info=json.loads((DATA.parent/"provenance.json").read_text())
    detail=table("kaggle_quality",True).rename_axis("Variable").reset_index()
    inc=(detail.semantic_missing_pct-detail.observed_missing_pct).clip(lower=0)
    added=round(inc.sum()*len(data)/100)
    kpis([("Complétude",f"{1-data[FIELDS].isna().mean().mean():.1%}","21 champs du pipeline","check"),
          ("Manquants",cash(data[FIELDS].isna().sum().sum()),"Cellules après préparation","table"),
          ("Manques ajoutés",cash(added),"Écart avant/après contrôle sémantique","sliders"),
          ("Doublons exacts",info["input_exact_duplicates"],"Archive brute","layers")])
    a,b=st.columns(2)
    with a,card():
        st.subheader("Avant et après contrôle")
        chart=detail.assign(ecart=inc).nlargest(12,"ecart").sort_values("ecart")
        plot(px.bar(chart,x=["observed_missing_pct","semantic_missing_pct"],y="Variable",orientation="h",
              barmode="group",labels={"value":"Taux manquant (%)","variable":"Étape"}),height=390)
    with b,card():
        st.subheader("Manquants par mois")
        monthly=data[FIELDS].isna().groupby(data.Month).mean().reindex(MONTHS).mul(100)
        plot(px.imshow(monthly,aspect="auto",color_continuous_scale="Blues",
              labels={"color":"Manquants (%)"}),height=390)
    with card():
        st.subheader("Registre des contrôles")
        render_table(detail.assign(delta_points=inc,Type=data[detail.Variable].dtypes.astype(str).to_numpy()))
        st.caption("Le format et les bornes déterministes invalident certains champs. Les imputations et quantiles sont appris ensuite dans les plis.")
        with st.expander("Provenance et empreinte"):
            st.json(info)


def eda(data):
    with card():
        selection=filters(data)
        a,b,c=st.columns(3)
        x=a.selectbox("Variable numérique",NUM,index=NUM.index("Outstanding_Debt"))
        y=b.selectbox("Deuxième variable",NUM,index=NUM.index("Annual_Income"))
        category=c.selectbox("Variable qualitative",CAT)
    if selection.empty:
        st.info("Aucune ligne pour les filtres choisis.")
        return
    small=selection.sample(min(5000,len(selection)),random_state=42)
    d,bivariate,cat,corr,descriptive=st.tabs(["Distributions","Bivarié","Catégories","Corrélations","Descriptifs et manquants"])
    with d:
        a,b=st.columns(2)
        with a,card():
            st.subheader("Histogramme par classe")
            plot(px.histogram(small,x=x,color=TARGET,color_discrete_map=COLORS,
                   histnorm="probability density",barmode="overlay",opacity=.54,nbins=42),height=300)
        with b,card():
            st.subheader("Densités lissées")
            fig=go.Figure()
            for label,rows in small.groupby(TARGET):
                v=rows[x].dropna()
                if v.nunique()>1:
                    points=np.linspace(v.quantile(.01),v.quantile(.99),100)
                    fig.add_scatter(x=points,y=gaussian_kde(v)(points),name=label,line={"color":COLORS[label]})
            plot(fig,height=300)
        a,b=st.columns(2)
        with a:
            plot(px.box(small,x=TARGET,y=x,color=TARGET,color_discrete_map=COLORS))
        with b:
            plot(px.violin(small,x=TARGET,y=x,color=TARGET,color_discrete_map=COLORS,box=True))
        st.caption("Échantillon descriptif reproductible, au plus 5 000 lignes. Les densités normalisent les classes séparément.")
    with bivariate:
        plot(px.scatter(small,x=x,y=y,color=TARGET,color_discrete_map=COLORS,opacity=.45,render_mode="svg"),height=370)
        st.caption("Les points décrivent des observations client–mois. Le graphe ne démontre pas une relation causale.")
    with cat:
        a,b=st.columns(2)
        with a:
            counts=selection[category].fillna("Manquant").value_counts()
            plot(px.bar(counts,x=counts.index,y=counts.values,labels={"x":category,"y":"Effectif"}))
        with b:
            plot(donut(selection[TARGET].value_counts(),"Lignes"))
    with corr:
        plot(px.imshow(selection[NUM].corr(method="spearman"),zmin=-1,zmax=1,color_continuous_scale="RdBu_r",
              labels={"color":"Spearman"}),height=500)
        st.caption("Spearman décrit l’association monotone sur les paires observées.")
    with descriptive:
        render_table(selection[NUM].describe().T.rename_axis("Variable").reset_index())
        missing=selection[FIELDS].isna().mean().mul(100).sort_values()
        plot(px.bar(missing,x=missing.values,y=missing.index,orientation="h",
                   labels={"x":"Manquants (%)","y":"Variable"}),height=430)
        st.subheader("Évolution de la composition des classes par mois")
        monthly_share = (selection.pivot_table(index="Month", columns=TARGET, values=GROUP,
                                                aggfunc="count", fill_value=0)
                         .reindex(MONTHS).fillna(0))
        monthly_share = monthly_share.div(monthly_share.sum(axis=1).replace(0, np.nan), axis=0)
        plot(px.bar(monthly_share.reset_index().melt(id_vars="Month", var_name=TARGET, value_name="Part"),
                    x="Month", y="Part", color=TARGET, barmode="stack",
                    category_orders={"Month": MONTHS, TARGET: LABELS}, color_discrete_map=COLORS,
                    labels={"Part":"Part des observations","Month":"Mois"}), height=360)
        st.caption("La composition mensuelle est descriptive ; les observations d’un même client sont répétées au fil des mois.")


def statistics(data):
    rows=table("statistics")
    a,b=st.columns([1.1,1])
    with a,card():
        st.subheader("Tests transversaux de janvier")
        render_table(rows)
        st.caption("Une ligne par client. p_bh indique la correction de Benjamini–Hochberg à l’échelle des cinq tests.")
    with b,card():
        st.subheader("Tailles d’effet")
        plot(px.bar(rows,x="effect",y="feature",color="effect_name",orientation="h",
                    labels={"effect":"Taille d’effet","feature":"Variable","effect_name":"Mesure"}),height=300)
        st.caption("Comparer les effets à l’intérieur de leur famille. Le V de Cramér et η² de rang ne sont pas interchangeables.")
    with card():
        field=st.selectbox("Explorer une variable testée",rows.feature)
        st.caption("Graphique descriptif de janvier sur le panel complet. Le test ci-dessus est calculé sur l’apprentissage.")
        monthly=data.loc[data.Month.eq(MONTHS[0])]
        if field in NUM:
            plot(px.box(monthly,x=TARGET,y=field,color=TARGET,color_discrete_map=COLORS))
            st.write("H₀ · Distributions identiques entre classes. H₁ · Au moins une distribution diffère.")
        else:
            t=pd.crosstab(monthly[field],monthly[TARGET],normalize="index")
            plot(px.imshow(t,color_continuous_scale="Blues",text_auto=".2f",labels={"color":"Part"}))
            st.write("H₀ · Indépendance entre la catégorie et la classe. H₁ · Association entre les deux.")
        st.caption("Un rejet à 5 % après correction ne suffit pas à établir une importance pratique ou une causalité.")


def features(data):
    sample=sanitize(data.sample(min(len(data),6000),random_state=42))
    formulas={"Debt_to_income":("Outstanding_Debt","Annual_Income"),
              "EMI_to_salary":("Total_EMI_per_month","Monthly_Inhand_Salary"),
              "Investment_to_salary":("Amount_invested_monthly","Monthly_Inhand_Salary")}
    with card():
        ratio=st.selectbox("Ratio analysé",ENGINEERED)
        numerator,denominator=formulas[ratio]
        st.latex(r"\mathrm{"+ratio.replace("_",r"\_")+r"}=\frac{\mathrm{"+numerator.replace("_",r"\_")+r"}}{\mathrm{"+denominator.replace("_",r"\_")+"}}")
        st.caption("Un dénominateur non valide laisse le ratio manquant. Le pipeline impute, borne et standardise à l’intérieur des plis.")
        a,b=st.columns(2)
        for area,column in [(a,numerator),(b,ratio)]:
            series=sample[column].dropna()
            with area:
                plot(px.histogram(series[series.le(series.quantile(.99))],nbins=35,labels={"value":column}))
    a,b=st.columns(2)
    with a,card():
        st.subheader("Corrélations de rang")
        plot(px.imshow(sample[[*ENGINEERED,numerator,denominator]].corr(method="spearman"),
              zmin=-1,zmax=1,color_continuous_scale="RdBu_r"))
    with b,card():
        st.subheader("Études d’ablation")
        robustness=table("robustness")
        render_table(robustness[robustness.scenario.str.contains("Ablation|Référence",na=False)])
        st.caption("Un effet d’ablation dépend du modèle, des variables restantes et du test interne.")
