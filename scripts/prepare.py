"""Importe le fichier brut ou le panel historique en supprimant les identifiants directs."""
import argparse
import hashlib
import json
import pandas as pd
from src.preprocessing import DATA, FIELDS, GROUP, ROOT, TARGET, load_panel, sanitize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--kaggle", action="store_true", help="Projection et nettoyage déterministe du train Kaggle")
    args = parser.parse_args()
    data = pd.read_csv(args.input, low_memory=False)
    fields = FIELDS + ["Month", GROUP, TARGET]
    reduced = data[fields].copy()
    reduced[GROUP] = reduced[GROUP].map(
        {key: f"C{index:05d}" for index, key in enumerate(sorted(reduced[GROUP].dropna().unique()))}
    )
    DATA.parent.mkdir(parents=True, exist_ok=True)
    staged = DATA.with_name("staged.csv.gz")
    reduced.to_csv(staged, index=False)
    validated = load_panel(staged)
    if args.kaggle:
        from src.analysis import quality
        quality(validated).to_csv(ROOT / "results/kaggle_quality.csv")
        validated[FIELDS] = sanitize(validated, ratios=False)
    validated.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})
    staged.unlink()
    info = {"source": "Copie historique train_clean.csv" if args.historical else "CSV brut fourni localement",
            "input_uri": "https://www.kaggle.com/datasets/parisrohan/credit-score-classification" if args.kaggle else None,
            "input_sha256": hashlib.sha256(open(args.input, "rb").read()).hexdigest(),
            "input_rows": len(data), "input_columns": len(data.columns),
            "input_exact_duplicates": int(data.duplicated().sum()),
            "panel_rows": len(validated), "customers": validated[GROUP].nunique(),
            "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()}
    if args.kaggle:
        info["source"] = "Kaggle train.csv, projection pseudonymisée et nettoyage déterministe"
    (ROOT / "data/processed/provenance.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    main()
