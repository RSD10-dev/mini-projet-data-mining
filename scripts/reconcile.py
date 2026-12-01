"""Recalcule toutes les prédictions test, vérifie le benchmark et ajoute le Brier."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits
from scripts.train import RESULTS, group_split
from src.evaluation import indicators, group_ci
from src.models import load_model
from src.preprocessing import DATA, FIELDS, GROUP, LABELS, ROOT, TARGET, load_panel


def run(check_only=False):
    benchmark = pd.read_csv(RESULTS / "benchmark.csv")
    _, test = group_split(load_panel())
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    actual = test[TARGET].to_numpy()
    frames, details = [], []
    for row in benchmark.itertuples():
        model = load_model(row.model)
        order = [list(model.classes_).index(label) for label in LABELS]
        probs = model.predict_proba(test[FIELDS])[:, order]
        np.testing.assert_array_equal(np.isfinite(probs), True)
        assert (probs >= 0).all()
        np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-6)
        pred = np.asarray(LABELS)[probs.argmax(axis=1)]
        np.testing.assert_array_equal(pred, np.asarray(model.predict(test[FIELDS])).ravel())
        scores = indicators(actual, pred, probs)
        for key, value in scores.items():
            if hasattr(row, key):
                np.testing.assert_allclose(getattr(row, key), value, atol=1e-8)
        np.testing.assert_array_equal(
            confusion_matrix(actual, pred, labels=LABELS),
            pd.read_csv(RESULTS / f"confusion_{row.model}.csv", index_col=0).values)
        np.testing.assert_allclose(group_ci(actual, pred, test[GROUP], config["bootstrap"], config["seed"]),
                                   [row.f1_ci_low, row.f1_ci_high])
        benchmark.loc[row.Index, "brier_multiclass"] = scores["brier_multiclass"]
        precision, recall, f1, n = precision_recall_fscore_support(actual, pred, labels=LABELS, zero_division=0)
        details.append(pd.DataFrame(dict(model=row.model, classe=LABELS, precision=precision, recall=recall,
                                         f1=f1, effectif=n)))
        frames.append(pd.DataFrame(probs, columns=[f"P_{x}" for x in LABELS]).assign(
            model=row.model, ligne=np.arange(len(test)), cible=actual, prediction=pred))
        print(row.model, f"{len(test):,} lignes et métriques concordantes", flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    errors = pd.concat(details, ignore_index=True)
    path = RESULTS / "test_predictions.csv.gz"
    if check_only:
        pd.testing.assert_frame_equal(pd.read_csv(path), predictions, check_exact=False)
        pd.testing.assert_frame_equal(pd.read_csv(RESULTS / "per_class.csv"), errors, check_exact=False)
        return
    benchmark.to_csv(RESULTS / "benchmark.csv", index=False)
    errors.to_csv(RESULTS / "per_class.csv", index=False)
    predictions.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    audit = dict(rows=len(test), clients=test[GROUP].nunique(), models=len(benchmark),
                 predictions=len(predictions), dataset_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                 predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (RESULTS / "evaluation_integrity.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args().check_only)
