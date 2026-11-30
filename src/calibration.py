"""Calibration logistique multiclasse à partir de marges hors pli client."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


class GroupCalibratedMargin(ClassifierMixin, BaseEstimator):
    """Interface d'inférence compatible avec le pipeline sauvegardé."""
    def __init__(self, base, calibrator):
        self.base = base
        self.calibrator = calibrator
        self.classes_ = calibrator.classes_

    def fit(self, x, y, *, groups):
        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=43).split(x, y, groups))
        fitted = clone(self.base).fit(x, y)
        calibrated = calibrate_margin(fitted, x, y, groups, splits)
        self.base, self.calibrator, self.classes_ = calibrated.base, calibrated.calibrator, calibrated.classes_
        return self

    @staticmethod
    def scores(base, x):
        estimator = base[-1]
        return estimator.svm_.decision_function(estimator.project(base[:-1].transform(x)))

    def predict_proba(self, x):
        return self.calibrator.predict_proba(self.scores(self.base, x))

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

    def __getitem__(self, index):
        return self.base[index]


def calibrate_margin(fitted, x, y, groups, splits):
    margins = np.full((len(x), len(fitted.classes_)), np.nan)
    visits = np.zeros(len(x), dtype=int)
    for train, valid in splits:
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[valid])
        model = clone(fitted).set_params(memory=None).fit(x.iloc[train], y.iloc[train])
        np.testing.assert_array_equal(model.classes_, fitted.classes_)
        margins[valid] = GroupCalibratedMargin.scores(model, x.iloc[valid])
        visits[valid] += 1
    assert np.isfinite(margins).all() and (visits == 1).all()
    link = LogisticRegression(C=1., max_iter=500).fit(margins, y)
    return GroupCalibratedMargin(fitted, link)
