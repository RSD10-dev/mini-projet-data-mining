"""Point d'entrée de l'espace CreditScore Intelligence."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src.preprocessing import DATA, ROOT
from src.ui import analytics, experiments, prediction, resources
from src.ui.data import available, panel, table
from src.ui.design import TITLES, headline, sidebar, styles

DESCRIPTIONS = {
    "prediction":"Évaluez un profil avec un modèle entraîné et examinez ses probabilités et sensibilités.",
    "batch":"Validez un CSV, calculez les probabilités et exportez les résultats du lot.",
    "explorer":"Filtrez les observations client–mois, examinez les variables et exportez la sélection.",
    "quality":"Comparez les valeurs manquantes avant et après les contrôles déterministes.",
    "eda":"Explorez les distributions et les associations des champs du panel.",
    "statistics":"Examinez les cinq tests transversaux et leurs tailles d’effet.",
    "features":"Comprenez les ratios financiers et leurs effets dans les études d’ablation.",
    "benchmark":"Classez les treize modèles selon les métriques de validation et de test.",
    "optimization":"Examinez les configurations, les scores par pli et les coûts observés.",
    "comparison":"Comparez plusieurs modèles sur des mesures et des courbes communes.",
    "performance":"Interprétez les erreurs, la discrimination et la calibration du modèle choisi.",
    "robustness":"Évaluez la sensibilité aux perturbations et les écarts entre sous-groupes.",
    "explainability":"Examinez les facteurs globaux et les explications de référence.",
    "documentation":"Accédez au rapport, aux preuves de validation et aux instructions de reproduction.",
}


def main():
    st.set_page_config(page_title="CreditScore Intelligence",page_icon=str(ROOT/"assets/icons/creditscore.svg"),
                       layout="wide",initial_sidebar_state="auto")
    st.html(f"<style>{styles()}</style>")
    bench=table("benchmark")
    route=st.query_params.get("page","dashboard")
    route=route if route in TITLES else "dashboard"
    sidebar(route,len(available(bench)),len(bench))
    if route!="dashboard":
        headline(route,DESCRIPTIONS[route])
    if route=="documentation":
        resources.documentation()
        return
    if not DATA.is_file():
        st.error("Le panel local est absent. Retrouvez data/processed/panel.csv.gz dans la livraison complète.")
        return
    experiment_pages={"benchmark":experiments.benchmark,"optimization":experiments.optimization,
                      "comparison":experiments.comparison,"performance":experiments.performance}
    if route in experiment_pages:
        if bench.empty:
            st.error("Résultats expérimentaux indisponibles.")
        else:
            experiment_pages[route](bench)
    elif route in {"robustness","explainability"}:
        {"robustness":experiments.robustness,"explainability":experiments.explainability}[route]()
    else:
        data=panel()
        if route in {"prediction","batch","dashboard"}:
            {"prediction":prediction.individual,"batch":prediction.batch,"dashboard":analytics.dashboard}[route](data,bench)
        else:
            {"explorer":analytics.explorer,"quality":analytics.quality,"eda":analytics.eda,
             "statistics":analytics.statistics,"features":analytics.features}[route](data)


main()
st.html('<span class="cs-ready" aria-hidden="true" style="display:none"></span>')
