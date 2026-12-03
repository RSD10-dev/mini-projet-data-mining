"""Vérifie les artefacts livrés et produit les empreintes reproductibles."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.train import RESULTS, group_split
from src.models import load_model, model_path, predict_table
from src.preprocessing import DATA, GROUP, LABELS, ROOT, TARGET, load_panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    benchmark = pd.read_csv(RESULTS / "benchmark.csv")
    assert not benchmark.model.duplicated().any()
    assert len(benchmark) == (13 if args.extended else 10)
    train, test = group_split(load_panel())
    assert set(train[GROUP]).isdisjoint(test[GROUP])
    manifest = {}
    for name in benchmark.model:
        model = load_model(name)
        profile = test.drop(columns=[GROUP, TARGET]).head(30)
        scores = predict_table(model, profile)
        probs = scores[[f"P_{label}" for label in LABELS]].to_numpy()
        assert np.isfinite(probs).all()
        assert (probs >= 0).all()
        np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-6)
        np.testing.assert_array_equal(scores.Prediction, np.asarray(model.predict(profile)).ravel())
        cm = pd.read_csv(RESULTS / f"confusion_{name}.csv", index_col=0)
        assert cm.to_numpy().sum() == len(test)
        if name != "Zero-R":
            grid = pd.read_csv(RESULTS / f"search_{name}.csv")
            assert {f"split{i}_test_score" for i in range(5)}.issubset(grid.columns)
        path = model_path(name)
        manifest[name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"{name}: chargement, 30 prédictions, métriques et recherche vérifiés.")
    libs = ["scikit-learn", "scipy", "numpy", "joblib", "pandas", "streamlit", "plotly"]
    if args.extended:
        libs += ["lightgbm", "xgboost", "catboost", "shap"]
    metadata = {"python": platform.python_version(), "platform": platform.system(),
                "libraries": {package: importlib.metadata.version(package) for package in libs},
                "panel_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "models": manifest}
    (ROOT / "artifacts/manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
