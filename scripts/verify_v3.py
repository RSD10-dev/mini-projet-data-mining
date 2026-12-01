"""Vérifie la cohérence des livrables V3 après les expériences."""
import hashlib
import json

import nbformat
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts.train import RESULTS, group_split
from src.preprocessing import DATA, GROUP, ROOT, TARGET, load_panel
from src.search_v3 import SPACES


def main():
    provenance = json.loads((DATA.parent / "provenance.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == provenance["sha256"]
    data = load_panel()
    historical = load_panel(DATA.with_name("panel_historique.csv.gz"))
    pd.testing.assert_frame_equal(data[[GROUP, "Month", TARGET]], historical[[GROUP, "Month", TARGET]])
    train, test = group_split(data)
    assert len(data) == 100000 and len(test) == 20000
    assert set(train[GROUP]).isdisjoint(test[GROUP])
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=43)
    for a, b in cv.split(train, train[TARGET], train[GROUP]):
        assert set(train.iloc[a][GROUP]).isdisjoint(train.iloc[b][GROUP])
    benchmark = pd.read_csv(RESULTS / "benchmark.csv").set_index("model")
    assert set(benchmark.index) == {"Zero-R", *SPACES} and len(benchmark) == 13
    columns = [f"split{i}_test_score" for i in range(5)]
    for name in SPACES:
        search = pd.read_csv(RESULTS / f"search_{name}.csv")
        row = benchmark.loc[name]
        initial = pd.read_csv(RESULTS / "v3_runs" / f"initial_{name}.csv")
        assert len(initial) == 5 and len(search) == row.candidates
        np.testing.assert_allclose(search[columns].mean(axis=1), search.mean_test_score)
        np.testing.assert_allclose(search[columns].std(axis=1, ddof=0), search.std_test_score)
        np.testing.assert_allclose(initial.test_score.mean(), row.cv_initial)
        np.testing.assert_allclose(search.mean_test_score.max(), row.cv_optimized)
    assert len(pd.read_csv(RESULTS / "statistics.csv")) == 5
    exact = pd.read_csv(RESULTS / "svm_exact_study.csv")
    assert len(exact) == 6 and set(exact.kernel) == {"linear", "rbf", "poly"}
    calibr = pd.read_csv(RESULTS / "svm_calibration.csv")
    assert len(calibr) == 2 and calibr[["log_loss", "brier_multiclass"]].notna().all().all()
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 9
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        assert 30 <= len(notebook.cells) <= 60
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert all(cell.execution_count is not None for cell in code)
        assert all(output.output_type != "error" for cell in code for output in cell.outputs)
        assert any(cell.outputs for cell in code)
    print(f"{benchmark.candidates.sum()} candidats, 13 modèles, 5 tests statistiques, 9 carnets exécutés.")


if __name__ == "__main__":
    main()
