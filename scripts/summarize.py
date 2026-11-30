"""Actualise la synthèse du README à partir des artefacts du benchmark."""
import pandas as pd
from scripts.train import RESULTS
from src.preprocessing import ROOT


def main():
    rows = pd.read_csv(RESULTS / "benchmark.csv").sort_values("cv_optimized", ascending=False)
    header = ["| Modèle | F1 CV initial | F1 CV optimisé | F1 test | Accuracy test |", "|---|---:|---:|---:|---:|"]
    metrics = [f"| {r.model} | {r.cv_initial:.4f} | {r.cv_optimized:.4f} | {r.f1_macro:.4f} | {r.accuracy:.4f} |"
               for r in rows.itertuples(index=False)]
    path = ROOT / "README.md"
    before, content = path.read_text(encoding="utf-8").split("<!-- BENCHMARK -->", 1)
    _, after = content.split("<!-- END BENCHMARK -->", 1)
    path.write_text(before + "<!-- BENCHMARK -->\n\n" + "\n".join(header + metrics) +
                    "\n\n<!-- END BENCHMARK -->" + after, encoding="utf-8")


if __name__ == "__main__":
    main()
