import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from scripts.train import group_split
from src.analysis import bh, statistical_tests
from src.evaluation import group_ci, indicators
from src.models import KernelMargin, load_model, model_path, predict_table
from src.preprocessing import FIELDS, GROUP, LABELS, TARGET, load_panel, pipeline, sanitize
import joblib


@pytest.fixture(scope="module")
def data():
    return load_panel()


def test_contract(data, tmp_path):
    assert len(data) == 100_000
    assert not {"ID", "Name", "SSN"}.intersection(data.columns)
    assert not data.duplicated([GROUP, "Month"]).any()
    bad = tmp_path / "invalid.csv"
    data.drop(columns=GROUP).head().to_csv(bad, index=False)
    with pytest.raises(ValueError, match=GROUP):
        load_panel(bad)


def test_cleaning(data):
    row = data[FIELDS].iloc[:1].copy().astype(object)
    row.loc[:, "Annual_Income"] = "200_"
    row.loc[:, "Outstanding_Debt"] = "100"
    row.loc[:, "Credit_History_Age"] = "12 Years and 1 Months"
    row.loc[:, "Age"] = "999"
    row.loc[:, "Monthly_Inhand_Salary"] = "0"
    assert sanitize(row).Debt_to_income.iloc[0] == .5
    assert sanitize(row).Credit_History_Age.iloc[0] == 145
    assert sanitize(row)[["Age", "EMI_to_salary"]].isna().all().all()


def test_disjoint_groups(data):
    train, test = group_split(data)
    assert set(train[GROUP]).isdisjoint(test[GROUP])
    assert len(train) + len(test) == len(data)
    assert set(test[TARGET]) == set(LABELS)


def test_roundtrip(data, tmp_path):
    train = data.sample(1000, random_state=1)
    model = pipeline(DecisionTreeClassifier(max_depth=4, random_state=1)).fit(train[FIELDS], train[TARGET])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    profiles = data[FIELDS].sample(12, random_state=2).copy()
    profiles["Occupation"] = "Nouvelle_modalite"
    output = predict_table(joblib.load(path), profiles)
    assert output.shape == (12, 4)
    np.testing.assert_allclose(output.filter(like="P_").sum(axis=1), 1.)
    np.testing.assert_array_equal(output.Prediction, model.predict(profiles))
    with pytest.raises(ValueError, match="Age"):
        predict_table(model, profiles.drop(columns="Age"))
    assert clone(model).steps[-1][1].max_depth == 4


def test_train_only_clipping(data):
    train = data.sample(500, random_state=1)
    model = pipeline(DecisionTreeClassifier(max_depth=2)).fit(train[FIELDS], train[TARGET])
    clip = model[1].named_transformers_["num"][1]
    before = clip.limits_.copy()
    model.predict(train[FIELDS].head().assign(Annual_Income=1e24))
    np.testing.assert_array_equal(before, clip.limits_)


def test_metrics():
    y = LABELS * 4
    p = np.eye(3)[np.arange(12) % 3]
    assert indicators(y, y, p)["f1_macro"] == 1.
    assert indicators(y, y, p)["pr_auc_macro"] == 1.
    np.testing.assert_allclose(group_ci(y, y, np.repeat(np.arange(4), 3), 15, 42), [1, 1])
    np.testing.assert_allclose(bh([.03, .001, .04]), [.04, .003, .04])


def test_stats(data):
    train, _ = group_split(data)
    results = statistical_tests(train)
    assert {"Kruskal-Wallis", "Khi-deux", "Shapiro-Wilk", "Mann-Whitney U"}.issubset(set(results.test))
    assert results.h0.notna().all() and results.h1.notna().all()
    assert results.p_bh.dropna().between(0, 1).all()
    assert results.n.max() <= train[GROUP].nunique()
    defined = results.loc[results.effect.notna()]
    rank = defined.effect_name.eq("Rank-biserial")
    assert defined.loc[~rank, "effect"].between(0, 1).all()
    assert defined.loc[rank, "effect"].between(-1, 1).all()


def test_svm():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(45, 6))
    y = np.resize(LABELS, 45)
    for kernel in ["linear", "rbf", "poly"]:
        model = KernelMargin(kernel=kernel, components=15).fit(X, y)
        np.testing.assert_allclose(model.predict_proba(X).sum(1), 1.)
        np.testing.assert_array_equal(model.classes_[model.predict_proba(X).argmax(1)], model.predict(X))


def test_shipped_model(data):
    if not model_path("Zero-R").exists():
        pytest.skip("Artefact généré après entraînement")
    model = load_model("Zero-R")
    assert len(predict_table(model, data.head(4))) == 4
