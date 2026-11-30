"""Diagnostics secondaires sur un modèle fixé par validation interne."""
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from scripts.train import RESULTS, group_split
from src.analysis import quality, statistical_tests
from src.calibration import GroupCalibratedMargin
from src.models import catalog, load_model
from src.preprocessing import FIELDS, GROUP, LABELS, NUM, ROOT, TARGET, MONTHS, load_panel, pipeline, sanitize


def figure(name):
    plt.tight_layout()
    plt.savefig(ROOT / "assets" / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close()


def descriptive(train):
    cleaned = sanitize(train)
    cleaned[NUM].describe().T.to_csv(RESULTS / "descriptive.csv")
    quality(train).to_csv(RESULTS / "quality.csv")
    statistical_tests(train).to_csv(RESULTS / "statistics.csv", index=False)
    source_quality = RESULTS / "kaggle_quality.csv"
    raw_quality = pd.read_csv(source_quality, index_col=0) if source_quality.exists() else quality(train)
    raw_quality.sort_values("semantic_missing_pct").plot.barh(figsize=(8, 7))
    plt.xlabel("% de valeurs manquantes")
    figure("quality")
    feat = ["Outstanding_Debt", "Delay_from_due_date", "Credit_Utilization_Ratio"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for col, ax in zip(feat, axes):
        values = cleaned[col]
        high = values.quantile(.99)
        ax.boxplot([values.loc[train[TARGET].eq(c) & values.le(high)].dropna() for c in LABELS])
        ax.set_xticks(range(1, 4), LABELS)
        ax.set_title(col.replace("_", " "))
    figure("class_boxplots")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    debt = cleaned.Outstanding_Debt
    cap = debt.quantile(.99)
    for label in LABELS:
        values = debt[train[TARGET].eq(label) & debt.le(cap)].dropna().to_numpy()
        values = np.random.default_rng(42).choice(values, min(len(values), 4000), replace=False)
        grid = np.linspace(0., cap, 160)
        axes[0].plot(grid, gaussian_kde(values)(grid), label=label)
    axes[0].set(xlabel="Dette restante", ylabel="Densité estimée", title="Dette par classe (KDE)")
    axes[0].legend()
    payment = pd.crosstab(train[TARGET], cleaned.Payment_of_Min_Amount, normalize="index")
    payment.plot.bar(stacked=True, ax=axes[1], rot=0)
    axes[1].set(ylabel="Fraction de la classe", xlabel="Classe", title="Paiement du minimum")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3, fontsize=8)
    figure("distributions")
    corr = cleaned[NUM].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    names = [field.replace("_", " ") for field in NUM]
    ax.set_xticks(range(len(names)), names, rotation=80, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    fig.colorbar(image)
    figure("correlation")


def run(shap_enabled, model_name=None):
    data = load_panel()
    train, test = group_split(data)
    descriptive(train)
    benchmark = pd.read_csv(RESULTS / "benchmark.csv")
    name = model_name or benchmark.sort_values("cv_optimized", ascending=False, kind="stable").iloc[0].model
    model = load_model(name)
    x, y = test[FIELDS], test[TARGET]
    rng = np.random.default_rng(42)

    def score(candidate, inputs=x, labels=y):
        prediction = np.asarray(candidate.predict(inputs)).ravel()
        return f1_score(labels, prediction, average="macro", labels=LABELS, zero_division=0)

    def refit(design, subset, inputs):
        if isinstance(model, GroupCalibratedMargin):
            return GroupCalibratedMargin(design, model.calibrator).fit(inputs, subset[TARGET], groups=subset[GROUP])
        return design.fit(inputs, subset[TARGET])

    base_pipeline = model.base if isinstance(model, GroupCalibratedMargin) else model

    base_score = score(model)
    points = [("Référence", base_score)]
    for rate in [.05, .15, .30]:
        altered = x.copy()
        cols = ["Outstanding_Debt", "Monthly_Inhand_Salary", "Delay_from_due_date"]
        altered[cols] = altered[cols].mask(rng.random((len(x), len(cols))) < rate)
        points.append((f"Masquage aléatoire {rate:.0%} sur trois champs", score(model, altered)))
    altered = x.copy()
    altered["Outstanding_Debt"] *= rng.lognormal(0., .2, len(x))
    points.append(("Bruit multiplicatif sur la dette", score(model, altered)))
    no_ratios = refit(pipeline(clone(model[-1]), ratios=False), train, train[FIELDS])
    points.append(("Ablation des trois ratios", score(no_ratios)))
    dropped_proxy = refit(clone(base_pipeline), train, train[FIELDS].assign(Credit_Mix=np.nan))
    points.append(("Ablation de Credit_Mix", score(dropped_proxy, x.assign(Credit_Mix=np.nan))))
    cutoff_train = train[train.Month.isin(MONTHS[:6])]
    cutoff_test = test[test.Month.isin(MONTHS[6:])]
    temporal = pipeline(catalog()["Gradient Boosting"][0]).fit(cutoff_train[FIELDS], cutoff_train[TARGET])
    points.append(("Jan–juin → juil–août, clients disjoints", score(temporal, cutoff_test[FIELDS], cutoff_test[TARGET])))
    seen = train[train.Month.isin(MONTHS[6:])]
    points.append(("Jan–juin → juil–août, clients déjà vus", score(temporal, seen[FIELDS], seen[TARGET])))
    pd.DataFrame(points, columns=["scenario", "f1_macro"]).assign(delta=lambda t: t.f1_macro - base_score).to_csv(
        RESULTS / "robustness.csv", index=False
    )

    evaluation = test[[TARGET, "Month"]].assign(predicted=np.asarray(model.predict(x)).ravel(), age=sanitize(x).Age)
    evaluation["age_group"] = pd.cut(evaluation.age, [17, 29, 44, 100], labels=["18–29", "30–44", "45+"]).astype(object).fillna("Manquant")
    for feature in ["Month", "age_group"]:
        rows = []
        for group, subset in evaluation.groupby(feature):
            truth, pred = subset[TARGET], subset.predicted
            poor = truth.eq("Poor")
            rows.append({"group": group, "rows": len(subset), "accuracy": (truth == pred).mean(),
                         "f1_macro": f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0),
                         "poor_recall": pred[poor].eq("Poor").mean(), "true_poor_rate": poor.mean()})
        pd.DataFrame(rows).to_csv(RESULTS / f"errors_{feature}.csv", index=False)

    # Learning curve groupée, sur un pli interne fixe, avec sous-ensembles emboîtés.
    inner, validation = group_split(train, 43)
    customers = rng.permutation(inner[GROUP].unique())
    learning = []
    for fraction in json.loads((ROOT / "configs/experiment.json").read_text())["learning_fractions"]:
        subset = inner[inner[GROUP].isin(customers[:int(fraction * len(customers))])]
        fitted = refit(clone(base_pipeline), subset, subset[FIELDS])
        learning.append((fraction, len(subset), score(fitted, subset[FIELDS], subset[TARGET]),
                         score(fitted, validation[FIELDS], validation[TARGET])))
    pd.DataFrame(learning, columns=["fraction", "rows", "train_f1", "validation_f1"]).to_csv(
        RESULTS / "learning.csv", index=False
    )

    sampled = test.sample(min(2200, len(test)), random_state=42)
    impact = permutation_importance(model, sampled[FIELDS], sampled[TARGET], n_repeats=4,
                                    random_state=42, scoring="f1_macro")
    pd.DataFrame({"feature": FIELDS, "mean": impact.importances_mean, "sd": impact.importances_std}
                 ).sort_values("mean", ascending=False).to_csv(RESULTS / "permutation.csv", index=False)
    reference = sampled[FIELDS]
    debt = sanitize(reference).Outstanding_Debt.dropna()
    pdp = []
    for value in np.quantile(debt, np.linspace(.05, .95, 13)):
        p = model.predict_proba(reference.assign(Outstanding_Debt=value)).mean(axis=0)
        pdp.extend((value, label, v) for label, v in zip(model.classes_, p))
    pd.DataFrame(pdp, columns=["debt", "class", "score"]).to_csv(RESULTS / "pdp.csv", index=False)

    forest = load_model("Random Forest")
    variables = forest[:-1].get_feature_names_out()
    pd.DataFrame({"feature": variables, "importance": forest[-1].feature_importances_}
                 ).sort_values("importance", ascending=False).to_csv(RESULTS / "forest_importance.csv", index=False)
    (RESULTS / "diagnostics.json").write_text(json.dumps({"model": name, "explainability_forest": "Random Forest", "temporal_model": "Gradient Boosting initial"}))
    if shap_enabled:
        import shap
        source = forest[:-1].transform(sampled[FIELDS].head(120))
        explainer = shap.TreeExplainer(forest[-1])
        classes = list(forest.classes_)
        values = explainer(source, check_additivity=False)
        values.feature_names = list(variables)
        poor = classes.index("Poor")
        explanation = values[:, :, poor]
        np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1),
                                   forest[-1].predict_proba(source)[:, poor], atol=1e-5)
        shap.plots.bar(explanation, max_display=14, show=False)
        figure("shap_summary")
        shap.plots.beeswarm(explanation, max_display=14, show=False)
        figure("shap_beeswarm")
        shap.plots.waterfall(explanation[0], max_display=12, show=False)
        figure("shap_waterfall")


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap", action="store_true")
    parser.add_argument("--model", help="Force un modèle disponible pour un diagnostic explicite")
    parser.add_argument("--eda-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.eda_only:
            descriptive(group_split(load_panel())[0])
        else:
            run(args.shap, args.model)
