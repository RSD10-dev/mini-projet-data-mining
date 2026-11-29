"""Rapport, méthodes et vérifications reproductibles."""
import streamlit as st
from src.preprocessing import ROOT
from src.ui.design import card


def documentation():
    docs=ROOT/"docs"
    a,b=st.columns([1.2,1])
    with a,card():
        st.subheader("Rapport scientifique")
        st.write("Classification du score observé sur un panel mensuel et évaluation sur des clients distincts.")
        report=docs/"Rapport_MiniProject.pdf"
        st.download_button(report.name,report.read_bytes(),report.name,"application/pdf",type="primary")
        st.caption("Le PDF téléchargé peut être ouvert localement dans le navigateur.")
        st.markdown("**Contributions** · RSD10, RSD12, SIAD21 et SIAD23")
        st.write("Les résultats restent académiques. Le test interne a déjà été consulté et ne constitue pas une validation externe.")
    with b,card():
        st.subheader("Méthodes et vérification")
        files=["AUDIT_FINAL.md","Matrice_conformite.md","Guide.md","Guide_V5.md","Publication_GitHub.md","References.md","Dictionnaire.md","Model_Card.md"]
        for filename in files:
            path=docs/filename
            if path.is_file():
                st.download_button(filename,path.read_bytes(),filename,"text/markdown",width="stretch")
    with card():
        st.subheader("Rejouer une expérience")
        st.code("python -m scripts.run_pipeline --output ../creditscore-reproduction",language="bash")
        st.caption("Le pipeline scientifique s’exécute dans une copie séparée.")
        with st.expander("Journal de validation"):
            st.markdown((ROOT/"artifacts/Validation.md").read_text(encoding="utf-8"))
