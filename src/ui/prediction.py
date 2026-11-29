"""Prédiction individuelle, comparaison et lots CSV."""
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from src.batch import predict_csv
from src.models import predict_table
from src.preprocessing import CAT, FIELDS, NUM, sanitize
from src.ui.data import available, model, reference, render_table, select_model
from src.ui.design import COLORS, donut, plot, card

DISPLAY_ORDER = ("Good", "Standard", "Poor")
SECTIONS = {
    "Personal Information": ["Age"],
    "Income and Employment": ["Annual_Income", "Monthly_Inhand_Salary", "Occupation"],
    "Credit and Banking Profile": ["Num_Bank_Accounts", "Num_Credit_Card", "Credit_History_Age",
                                   "Credit_Mix", "Credit_Utilization_Ratio", "Num_Credit_Inquiries", "Changed_Credit_Limit"],
    "Loans and Debt": ["Outstanding_Debt", "Num_of_Loan", "Total_EMI_per_month", "Interest_Rate",
                       "Amount_invested_monthly", "Monthly_Balance"],
    "Payment Behaviour": ["Delay_from_due_date", "Num_of_Delayed_Payment", "Payment_of_Min_Amount", "Payment_Behaviour"],
}


def example_profile(data):
    medians = reference()
    return {field: f"{medians[field]:.6g}" if field in NUM and pd.notna(medians[field])
            else str(data[field].mode().iloc[0]) if field in CAT and not data[field].mode().empty
            else "" for field in FIELDS}


def reset_profile(values):
    for field in FIELDS:
        st.session_state["profile_" + field] = values.get(field, "")
    st.session_state.pop("assessment", None)
    st.session_state.pop("assessment_comparison", None)


def profile_frame(values):
    cleaned = {field: (value.strip() or np.nan) if isinstance(value, str) else value for field, value in values.items()}
    frame = pd.DataFrame([cleaned], columns=FIELDS)
    valid = sanitize(frame, ratios=False)
    invalid = frame[NUM].notna() & valid[NUM].isna()
    if invalid.any().any():
        raise ValueError("Valeurs numériques invalides : " + ", ".join(invalid.columns[invalid.iloc[0]]))
    if valid.isna().all(axis=None):
        raise ValueError("Renseignez au moins un champ ou chargez le profil d’exemple.")
    return frame


def assessment_pdf(name, out, financial, sensitivities):
    buffer = BytesIO()
    doc = Canvas(buffer, pagesize=A4)
    doc.setTitle("CreditScore Intelligence | Assessment")
    doc.setFillColor(colors.HexColor("#12223d"))
    doc.rect(0, 710, A4[0], 132, fill=1, stroke=0)
    doc.setFillColor(colors.white)
    doc.setFont("Helvetica-Bold", 22)
    doc.drawString(46, 782, "CreditScore Intelligence")
    doc.setFont("Helvetica", 12)
    doc.drawString(46, 755, "Note individuelle d'analyse | Usage academique")
    doc.setFillColor(colors.HexColor("#101d35"))
    doc.setFont("Helvetica-Bold", 15)
    doc.drawString(46, 678, f"{out.Prediction}  /  {name}")
    doc.setFont("Helvetica", 11)
    y = 644
    for label in DISPLAY_ORDER:
        doc.drawString(46, y, f"{label}: {out['P_'+label]:.2%}")
        y -= 22
    y -= 17
    for field, value in financial.items():
        display = f"{value:,.2f}" if pd.notna(value) else "Manquant"
        doc.drawString(46, y, f"{field.replace('_',' ')}: {display}")
        y -= 20
    y -= 10
    doc.drawString(46, y, "Sensibilite de P(Poor) au remplacement par une mediane d'apprentissage:")
    for item in sensitivities.itertuples(index=False, name=None):
        y -= 20
        doc.drawString(46, y, f"{item[0]}: {item[1]:+.4f}")
    doc.drawString(46, 112, "Les probabilites et sensibilites decrivent un modele academique.")
    doc.drawString(46, 94, "Le niveau de confiance ne constitue pas une garantie de fiabilite individuelle.")
    doc.save()
    return buffer.getvalue()


def form_input(data):
    values = {}
    for index, (title, fields) in enumerate(SECTIONS.items()):
        with st.expander(title, expanded=index < 2):
            for field in fields:
                label = field.replace("_", " ")
                key = "profile_" + field
                if field in CAT:
                    categories = sorted(set(data[field].dropna().astype(str)))
                    values[field] = st.selectbox(label, ["", *categories], key=key, accept_new_options=True,
                                                 format_func=lambda value: value or "Non renseigné")
                else:
                    values[field] = st.text_input(label, key=key, placeholder="Facultatif")
    return values


def analyze(name, frame):
    pipeline = model(name)
    prediction = predict_table(pipeline, frame).iloc[0]
    clean = sanitize(frame, ratios=False).iloc[0]
    financial = clean[["Annual_Income", "Monthly_Inhand_Salary", "Outstanding_Debt", "Total_EMI_per_month"]]
    drivers = ["Outstanding_Debt", "Interest_Rate", "Delay_from_due_date", "Annual_Income"]
    baseline = reference()
    alternatives = pd.concat([frame.assign(**{field: baseline[field]}) for field in drivers], ignore_index=True)
    delta = predict_table(pipeline, alternatives).P_Poor - prediction.P_Poor
    impact = pd.DataFrame({"Variable":[f.replace("_", " ") for f in drivers], "Delta P(Poor)":delta})
    return name, frame, prediction, financial, impact


def result_panel(assessment, bench):
    name, frame, prediction, financial, impact = assessment
    label = prediction.Prediction
    p = [float(prediction[f"P_{c}"]) for c in DISPLAY_ORDER]
    confidence = max(p)
    st.html(f'<div class="cs-result" style="--tone:{COLORS[label]}"><span>Classe prédite · {escape(name)}</span>'
            f'<b>{escape(label)}</b><span>Probabilité maximale · {confidence:.1%}</span></div>')
    a,b = st.columns([1, 1.45])
    with a:
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=confidence,
            number={"valueformat": ".0%", "font": {"size": 26}}, gauge={"axis":{"range":[0,1],"tickformat":".0%"},
            "bar":{"color":COLORS[label]}, "bgcolor":"#edf2fa"}))
        plot(gauge,height=150,key="confidence_gauge")
    with b:
        probabilities=go.Figure(go.Bar(y=DISPLAY_ORDER,x=p,orientation="h",
            marker_color=[COLORS[c] for c in DISPLAY_ORDER],text=[f"{v:.1%}" for v in p],
            hovertemplate="%{y} · %{x:.2%}<extra></extra>"))
        probabilities.update_xaxes(range=[0,1],tickformat=".0%")
        probabilities.update_yaxes(autorange="reversed")
        plot(probabilities,height=150,key="assessment_probabilities")
    st.caption("La probabilité maximale dépend du modèle et de sa calibration. Elle ne mesure pas le risque de défaut bancaire.")
    profile_tab, why_tab, compare_tab, export_tab = st.tabs(["Synthèse", "Sensibilité", "Comparer", "Exporter"])
    with profile_tab:
        render_table(financial.rename("Valeur observée").rename_axis("Indicateur").reset_index())
    with why_tab:
        figure=px.bar(impact,x="Delta P(Poor)",y="Variable",orientation="h")
        figure.update_traces(marker_color=["#cc3c4e" if d>0 else "#087f62" for d in impact["Delta P(Poor)"]])
        plot(figure,height=190,key="local_sensitivity")
        st.caption("Variation lorsque chaque champ est remplacé séparément par sa médiane d’apprentissage. Cette mesure décrit le modèle et n’établit pas de causalité.")
    with compare_tab:
        choices=available(bench)
        other = st.selectbox("Modèle de comparaison", choices,
                             index=next((i for i, option in enumerate(choices) if option != name),0),
                             key="compare_individual")
        if st.button("Compare Predictions"):
            rival = predict_table(model(other),frame).iloc[0]
            st.session_state["assessment_comparison"] = pd.DataFrame([prediction, rival],index=[name, other])
        if "assessment_comparison" in st.session_state:
            render_table(st.session_state["assessment_comparison"].rename_axis("Modèle").reset_index())
    with export_tab:
        export = pd.DataFrame([prediction]).assign(Model=name)
        st.download_button("Export Results",export.to_csv(index=False),"credit_assessment.csv","text/csv")
        combined = pd.concat([sanitize(frame,ratios=False).reset_index(drop=True),export.reset_index(drop=True)],axis=1)
        for field in CAT:
            combined[field]=combined[field].map(lambda x: "'" + x if isinstance(x,str) and x.startswith(("=","+","-","@","\t")) else x)
        st.download_button("Exporter le profil et son évaluation",combined.to_csv(index=False),"evaluation_complete.csv","text/csv")
        st.download_button("Generate Assessment Report", assessment_pdf(name,prediction,financial,impact),
                           "credit_assessment.pdf","application/pdf")


def individual(data, bench):
    left,right = st.columns([1,1.18],gap="medium")
    with left, card():
        st.subheader("Profil financier")
        name=select_model(bench,key="individual_model")
        row=bench.loc[bench.model.eq(name)].iloc[0]
        st.caption(f"Test groupé · F1 macro {row.f1_macro:.3f} · exactitude {row.accuracy:.1%} · AUC OvR {row.roc_auc_ovr:.3f}")
        a,b=st.columns(2)
        a.button("Load Example Profile",on_click=reset_profile,args=(example_profile(data),))
        b.button("Reset Form",on_click=reset_profile,args=({},))
        st.caption("Le profil d’exemple combine des médianes et des modes. Les pièces manquantes sont traitées par le pipeline.")
        with st.form("credit_profile"):
            fields=form_input(data)
            if st.form_submit_button("Analyze Credit Profile",type="primary",width="stretch"):
                try:
                    frame=profile_frame(fields)
                    with st.spinner("Évaluation du profil…"):
                        st.session_state["assessment"] = analyze(name,frame)
                    st.session_state.pop("assessment_comparison",None)
                except (ValueError, OSError) as error:
                    st.session_state.pop("assessment",None)
                    st.error(str(error))
    with right, card():
        st.subheader("Résultats de l’analyse")
        if "assessment" in st.session_state:
            result_panel(st.session_state["assessment"],bench)
        else:
            st.info("Renseignez le profil ou chargez l’exemple, puis lancez l’analyse.")


def batch(data,bench):
    a,b=st.columns([1,1.25],gap="medium")
    with a, card():
        st.subheader("Charger un fichier CSV")
        name=select_model(bench,key="batch_model")
        source=st.file_uploader("Déposez un fichier contenant les 21 champs",type=["csv"])
        c,d=st.columns(2)
        c.download_button("Modèle CSV",pd.DataFrame(columns=FIELDS).to_csv(index=False),"profils.csv","text/csv")
        d.download_button("Exemple CSV",data[FIELDS].head(4).to_csv(index=False),"profils_exemple.csv","text/csv")
        if source is not None:
            try:
                st.caption("Aperçu des cinq premières lignes · champs utilisés uniquement")
                render_table(pd.read_csv(BytesIO(source.getvalue()),nrows=5).reindex(columns=FIELDS))
            except (ValueError,UnicodeError) as error:
                st.error(str(error))
            if st.button("Traiter le lot",type="primary",width="stretch"):
                st.session_state.pop("batch_result",None)
                progress=st.progress(0,text="Lecture des entrées")
                try:
                    progress.progress(25,text="Validation et prédiction")
                    result=predict_csv(model(name),BytesIO(source.getvalue()))
                    progress.progress(100,text=f"{len(result):,} profils traités")
                    st.session_state["batch_result"]=(name,result)
                except (ValueError, TypeError, UnicodeError) as error:
                    progress.empty()
                    st.error(str(error))
    with b, card():
        st.subheader("Résultats du lot")
        if "batch_result" not in st.session_state:
            st.info("Les probabilités et la répartition des classes s’affichent après le traitement.")
            return
        used,result=st.session_state["batch_result"]
        st.caption(f"{used} · {len(result):,} profils")
        plot(donut(result.Prediction.value_counts().reindex(DISPLAY_ORDER,fill_value=0),"Profils"),height=235,key="batch_donut")
        labels=st.multiselect("Classes prédites",DISPLAY_ORDER,default=list(DISPLAY_ORDER))
        render_table(result.loc[result.Prediction.isin(labels)])
        st.download_button("Exporter les prédictions",result.to_csv(index=False),"predictions.csv","text/csv")
