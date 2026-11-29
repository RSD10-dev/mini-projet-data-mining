import numpy as np
import pandas as pd
import pytest

from src.preprocessing import FIELDS
from src.ui.prediction import SECTIONS, assessment_pdf, profile_frame


def test_financial_fields_are_exposed_and_validate():
    fields=[f for group in SECTIONS.values() for f in group]
    assert len(fields)==len(set(fields)) and set(fields)==set(FIELDS)
    frame=profile_frame({"Age":"35","Occupation":"Nouveau métier"})
    assert frame.Age.item()=="35" and pd.isna(frame.Outstanding_Debt.item())
    with pytest.raises(ValueError,match="invalides"):
        profile_frame({"Age":"950"})
    with pytest.raises(ValueError,match="au moins"):
        profile_frame({"Age":" "})


def test_assessment_pdf_bytes():
    row=pd.Series({"Prediction":"Good","P_Good":.65,"P_Poor":.1,"P_Standard":.25})
    content=assessment_pdf("LightGBM",row,pd.Series({"Annual_Income":20000,"Outstanding_Debt":np.nan}),
                           pd.DataFrame([["Dette",-.01]],columns=["Champ","Delta"]))
    assert content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
