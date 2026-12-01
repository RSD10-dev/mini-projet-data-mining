from sklearn.model_selection import StratifiedGroupKFold
import numpy as np
import pytest

from src.calibration import calibrate_margin
from src.models import KernelMargin
from src.preprocessing import FIELDS, GROUP, TARGET, load_panel, pipeline


def test_grouped_calibration_probabilities_and_overlap_guard():
    full = load_panel()
    ids = full[GROUP].drop_duplicates().sample(60, random_state=9)
    sample = full[full[GROUP].isin(ids)]
    x, y, groups = sample[FIELDS], sample[TARGET], sample[GROUP]
    base = pipeline(KernelMargin(kernel="linear")).fit(x, y)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=43).split(x, y, groups))
    fit = calibrate_margin(base, x, y, groups, splits)
    p = fit.predict_proba(x.head(20))
    assert p.shape == (20, 3)
    assert (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.)
    with pytest.raises(AssertionError):
        calibrate_margin(base, x, y, groups, [(np.arange(30), np.arange(5))])
