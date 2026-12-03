from io import BytesIO
import json
import hashlib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from src.batch import predict_csv
from src.preprocessing import DATA, FIELDS, TARGET, load_panel, pipeline


def test_panel_bytes():
    meta = json.loads(DATA.with_name("provenance.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == meta["sha256"]
    panel = load_panel()
    assert panel.shape == (100000, 24)
    assert not {"ID", "Name", "SSN"} & set(panel)


def test_batch_missing_unknown_invalid():
    data = load_panel().head(16)
    x = data[FIELDS].head(3).copy()
    model = pipeline(DummyClassifier()).fit(data[FIELDS], data[TARGET])
    x.loc[x.index[0], "Age"] = np.nan
    x.loc[x.index[1], "Occupation"] = "Catégorie inédite"
    result = predict_csv(model, BytesIO(x.to_csv(index=False).encode()))
    assert len(result) == 3
    np.testing.assert_allclose(result.filter(like="P_").sum(axis=1), 1)
    with pytest.raises(ValueError, match="Colonnes requises"):
        predict_csv(model, BytesIO(b"Age\n25\n"))
    with pytest.raises(ValueError, match="invalide pour Age"):
        predict_csv(model, BytesIO(x.assign(Age="abc").to_csv(index=False).encode()))
