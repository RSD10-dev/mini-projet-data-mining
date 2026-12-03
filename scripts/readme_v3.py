"""Insère dans le README V3 les mesures et figures effectivement produites."""
import pandas as pd

from src.preprocessing import ROOT


def main():
    results = ROOT / "results"
    benchmark = pd.read_csv(results / "benchmark.csv").sort_values("cv_optimized", ascending=False)
    best = benchmark.iloc[0]
    calibration = pd.read_csv(results / "svm_calibration.csv")
    key = ["| Modèle | CV initial ± σ | CV réglé ± σ | F1 test | Exactitude | Candidats | Temps global (s) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    key += [f"| {r.model} | {r.cv_initial:.3f} ± {r.cv_initial_std:.3f} | "
            f"{r.cv_optimized:.3f} ± {r.cv_optimized_std:.3f} | {r.f1_macro:.3f} | "
            f"{r.accuracy:.1%} | {r.candidates} | {r.fit_seconds:.1f} |" for r in benchmark.itertuples(index=False)]
    metrics = (f"**{best.model}** est retenu par CV ({best.cv_optimized:.3f}). Il obtient "
               f"**{best.f1_macro:.3f}** en F1 macro et **{best.accuracy:.1%}** en exactitude sur le test groupé. "
               f"L’intervalle bootstrap du F1 va de {best.f1_ci_low:.3f} à {best.f1_ci_high:.3f}. "
               f"La recherche couvre **{benchmark.candidates.sum()} configurations**, hors évaluation initiale.\n\n"
               f"Pour le SVM, la log-loss passe de {calibration.log_loss.iloc[0]:.3f} à "
               f"{calibration.log_loss.iloc[1]:.3f}. Le Brier multiclasses passe de "
               f"{calibration.brier_multiclass.iloc[0]:.3f} à {calibration.brier_multiclass.iloc[1]:.3f}. "
               "Ces comparaisons utilisent les mêmes clients de test et les mêmes marges du classifieur ajusté.")
    figures = "\n\n".join(f"![{label}](docs/screenshots/{name}.png)" for name, label in
                         [("01_executive_dashboard", "Tableau de bord exécuté dans Chromium"),
                          ("12_performance_analysis", "Analyse de performance dans Streamlit"),
                          ("02_credit_prediction", "Prédiction unitaire après soumission du formulaire")]
                         if (ROOT / "docs/screenshots" / f"{name}.png").exists())
    path = ROOT / "README.md"
    content = path.read_text(encoding="utf-8")
    for start, end, body in [("BENCHMARK", "END BENCHMARK", "\n".join(key)),
                             ("V3_DISCUSSION", "END V3_DISCUSSION", metrics),
                             ("SCREENSHOTS", "END SCREENSHOTS", figures)]:
        left, right = content.split(f"<!-- {start} -->", 1)
        end_marker = f"<!-- {end} -->"
        after = right.split(end_marker, 1)[1] if end_marker in right else right
        content = left + f"<!-- {start} -->\n\n{body}\n\n{end_marker}" + after
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
