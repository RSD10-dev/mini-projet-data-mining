"""Recherche V3 sur cinq plis, par modèle, avec agrégation après succès."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.metrics import f1_score, log_loss
from threadpoolctl import threadpool_limits

from scripts.train import RESULTS, evaluate, group_split
from src.calibration import calibrate_margin
from src.models import catalog, model_path
from src.preprocessing import FIELDS, GROUP, ROOT, TARGET, load_panel, pipeline
from src.search_v3 import SPACES, WeightedVoting


def run(names, jobs):
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    seed = config["seed"]
    train, test = group_split(load_panel(), seed)
    x, y, groups = train[FIELDS], train[TARGET], train[GROUP]
    group_cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed + 1)
    splits = list(group_cv.split(x, y, groups))
    assert set(groups).isdisjoint(test[GROUP])
    assert all(set(groups.iloc[a]).isdisjoint(groups.iloc[b]) for a, b in splits)
    out = RESULTS / "v3_runs"
    out.mkdir(exist_ok=True)
    for name, (estimator, _) in catalog(seed, True).items():
        if names and name not in names:
            continue
        print("START", name, flush=True)
        start = perf_counter()
        with TemporaryDirectory() as folder:
            memory = Memory(folder, verbose=0)
            if name == "Voting":
                estimator = WeightedVoting(estimator.estimators, cache=memory)
            base = pipeline(estimator).set_params(memory=memory)
            tune_x, tune_y, cv = x, y, splits
            if name == "KNN":
                customers = np.random.default_rng(seed + 10).choice(groups.unique(), 3000, replace=False)
                mask = groups.isin(customers)
                tune_x, tune_y = x.loc[mask], y.loc[mask]
                cv = list(group_cv.split(tune_x, tune_y, groups.loc[mask]))
            initial = cross_validate(base, tune_x, tune_y, cv=cv, scoring="f1_macro", n_jobs=jobs, error_score="raise")
            pd.DataFrame(initial).to_csv(out / f"initial_{name}.csv", index=False)
            if name in SPACES:
                budget, spaces = SPACES[name]
                prefix = base.steps[-1][0] + "__"
                spaces = spaces if isinstance(spaces, list) else [spaces]
                params = [{prefix + k: v for k, v in s.items()} for s in spaces]
                options = dict(cv=cv, scoring="f1_macro", n_jobs=jobs, error_score="raise")
                if budget and name != "Voting":
                    search = RandomizedSearchCV(base, params, n_iter=budget, random_state=seed, **options)
                else:
                    search = GridSearchCV(base, params, **options)
                search.fit(tune_x, tune_y)
                best = search.best_estimator_.set_params(memory=None)
                table = pd.DataFrame(search.cv_results_)
                table.to_csv(RESULTS / f"search_{name}.csv", index=False)
                additional_refit = 0.
                if name == "KNN":
                    refit_start = perf_counter()
                    best.fit(x, y)
                    additional_refit = perf_counter() - refit_start
                if name == "Voting":
                    best[-1].set_params(cache=None)
                index = search.best_index_
                optimized, sigma = search.best_score_, table.std_test_score.iloc[index]
                fit_seconds, candidates = float(search.refit_time_) + additional_refit, len(table)
                settings = search.best_params_
                kind = type(search).__name__
            else:
                refit_start = perf_counter()
                best = base.set_params(memory=None).fit(x, y)
                optimized, sigma = initial["test_score"].mean(), initial["test_score"].std()
                fit_seconds, candidates = perf_counter() - refit_start, 0
                settings, kind = {}, "Exempt"
        if name == "SVM":
            raw = best
            best = calibrate_margin(raw, x, y, groups, splits)
            known = test[TARGET]
            first, second = [m.predict_proba(test[FIELDS]) for m in (raw, best)]
            onehot = np.column_stack([known.eq(c) for c in best.classes_])
            scores = [dict(method=method, log_loss=log_loss(known, p, labels=best.classes_),
                           brier_multiclass=np.mean(np.sum((p-onehot)**2, axis=1)))
                      for method, p in [("Softmax des marges", first), ("Logistique hors pli client", second)]]
            pd.DataFrame(scores).to_csv(RESULTS / "svm_calibration.csv", index=False)
            from src.evaluation import curve_points
            pd.concat([pd.concat(curve_points(known, p)).assign(method=record["method"]) for record, p
                       in zip(scores, [first, second])]).to_csv(RESULTS / "svm_calibration_curves.csv", index=False)
        elapsed = perf_counter() - start
        row = evaluate(best, test[FIELDS], test[TARGET], test[GROUP], name, elapsed, config)
        row.update(cv_initial=initial["test_score"].mean(), cv_initial_std=initial["test_score"].std(),
                   cv_optimized=optimized, cv_optimized_std=sigma, candidates=candidates,
                   search_kind=kind, refit_seconds=fit_seconds, cv_rows=len(tune_x),
                   parameters=json.dumps(settings), train_f1=f1_score(y, np.asarray(best.predict(x)).ravel(), average="macro"))
        joblib.dump(best, model_path(name), compress=3)
        pd.DataFrame([row]).to_csv(out / f"model_{name}.csv", index=False)
        print("DONE", name, round(float(row["f1_macro"]), 5), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        paths = [RESULTS / "v3_runs" / f"model_{name}.csv" for name in catalog(42, True)]
        pd.concat([pd.read_csv(path) for path in paths], ignore_index=True).to_csv(RESULTS / "benchmark.csv", index=False)
    else:
        with threadpool_limits(limits=1):
            run(args.models, args.jobs)


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    main()
