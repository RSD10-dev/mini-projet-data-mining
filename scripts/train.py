import argparse
import json
import logging
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from threadpoolctl import threadpool_limits
from src.evaluation import indicators, curve_points, group_ci
from src.models import catalog, model_path
from src.preprocessing import FIELDS, GROUP, LABELS, ROOT, TARGET, load_panel, pipeline

RESULTS = ROOT / "results"


def group_split(data, seed=42, folds=5):
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    train, test = next(splitter.split(data, data[TARGET], data[GROUP]))
    return data.iloc[train].copy(), data.iloc[test].copy()


def evaluate(model, X, y, groups, name, training_seconds, config):
    start = perf_counter()
    p = model.predict_proba(X)
    elapsed = perf_counter() - start
    pred = np.asarray(model.classes_)[p.argmax(axis=1)]
    lower, upper = group_ci(y, pred, groups, config["bootstrap"], config["seed"])
    row = dict(model=name, fit_seconds=training_seconds, predict_seconds=elapsed,
               f1_ci_low=lower, f1_ci_high=upper, **indicators(y, pred, p))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=LABELS), index=LABELS, columns=LABELS)
    cm.to_csv(RESULTS / f"confusion_{name}.csv")
    points = pd.concat(curve_points(y, p), ignore_index=True)
    points.to_csv(RESULTS / f"curves_{name}.csv", index=False)
    return row


def run(optional, jobs, extensions_only=False):
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    seed, folds = config["seed"], config["folds"]
    data = load_panel()
    train, test = group_split(data, seed, folds)
    assert not set(train[GROUP]).intersection(test[GROUP])
    x, y, groups = train[FIELDS], train[TARGET], train[GROUP]
    cv = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed + 1).split(x, y, groups))
    for a, b in cv:
        assert not set(groups.iloc[a]).intersection(groups.iloc[b])
    summary = []
    output = RESULTS / ("extensions.csv" if extensions_only else "benchmark.csv")
    if output.exists():
        output.unlink()
    (RESULTS / "split.json").write_text(json.dumps({
        "train_rows": len(train), "test_rows": len(test), "train_clients": train[GROUP].nunique(),
        "test_clients": test[GROUP].nunique(), "folds": folds,
        "train_distribution": y.value_counts().to_dict(), "test_distribution": test[TARGET].value_counts().to_dict(),
    }, indent=2))
    for name, (estimator, grid) in catalog(seed, optional or extensions_only).items():
        if extensions_only and name not in {"XGBoost", "LightGBM", "CatBoost"}:
            continue
        logging.info("Entraînement : %s", name)
        base = pipeline(estimator)
        prefix = base.steps[-1][0] + "__"
        started = perf_counter()
        baseline = cross_val_score(base, x, y, cv=cv, scoring="f1_macro", n_jobs=jobs, error_score="raise")
        if grid:
            grids = grid if isinstance(grid, list) else [grid]
            search = GridSearchCV(base, [{prefix + key: values for key, values in space.items()} for space in grids],
                                  cv=cv, scoring="f1_macro", n_jobs=jobs, error_score="raise", return_train_score=False)
            search.fit(x, y)
            model = search.best_estimator_
            pd.DataFrame(search.cv_results_).to_csv(RESULTS / f"search_{name}.csv", index=False)
            params, score = search.best_params_, search.best_score_
        else:
            model = base.fit(x, y)
            params, score = {}, baseline.mean()
        fit_seconds = perf_counter() - started
        row = evaluate(model, test[FIELDS], test[TARGET], test[GROUP], name, fit_seconds, config)
        row.update(cv_initial=baseline.mean(), cv_optimized=score, parameters=json.dumps(params),
                   train_f1=f1_score(y, model.predict(x), average="macro"))
        joblib.dump(model, model_path(name), compress=3)
        summary.append(row)
        pd.DataFrame(summary).to_csv(output, index=False)
        logging.info("%s CV %.4f, test %.4f", name, score, row["f1_macro"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--extensions-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1):
        run(args.extended, args.jobs, args.extensions_only)


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    main()
