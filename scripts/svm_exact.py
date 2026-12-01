"""Compare noyaux exacts et Nyström sur les mêmes clients et plis."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from scripts.train import RESULTS, group_split
from src.models import KernelMargin
from src.preprocessing import FIELDS, GROUP, TARGET, load_panel, pipeline


def main():
    train, test = group_split(load_panel())
    customers = np.random.default_rng(52).choice(train[GROUP].unique(), 700, replace=False)
    subset = train[train[GROUP].isin(customers)]
    x, y, g = subset[FIELDS], subset[TARGET], subset[GROUP]
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=43).split(x, y, g))
    for a, b in splits:
        assert set(g.iloc[a]).isdisjoint(g.iloc[b])
    assert set(g).isdisjoint(test[GROUP])
    rows = []
    for family, estimator in [("SVC exact", SVC(degree=2, cache_size=256)),
                              ("Nyström", KernelMargin(components=96))]:
        base = pipeline(estimator)
        prefix = base.steps[-1][0] + "__"
        for kernel in ("linear", "rbf", "poly"):
            params = {"kernel": [kernel], "C": [.08, .35]}
            if kernel != "linear":
                params["gamma"] = [.015, .06]
            if kernel == "poly":
                params["degree"] = [2, 3]
            search = GridSearchCV(base, {prefix+k: v for k, v in params.items()}, scoring="f1_macro",
                                  cv=splits, n_jobs=2, error_score="raise")
            search.fit(x, y)
            pd.DataFrame(search.cv_results_).to_csv(RESULTS / f"svm_exact_{family}_{kernel}.csv", index=False)
            pred = search.predict(test[FIELDS])
            rows.append(dict(family=family, kernel=kernel, cv=search.best_score_,
                             cv_std=search.cv_results_["std_test_score"][search.best_index_],
                             test_f1=f1_score(test[TARGET], pred, average="macro"),
                             n_train=len(x), train_customers=len(customers), n_test=len(test),
                             median_fit_seconds=np.median(search.cv_results_["mean_fit_time"]),
                             params=str(search.best_params_)))
            print(family, kernel, rows[-1]["test_f1"], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "svm_exact_study.csv", index=False)


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    with threadpool_limits(limits=1):
        main()
