"""Contrat d'entrée et transformations apprises exclusivement pendant fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/panel.csv.gz"
MONTHS = "January February March April May June July August".split()
LABELS = ["Good", "Poor", "Standard"]
TARGET = "Credit_Score"
GROUP = "Customer_ID"
NUM = """Age Annual_Income Monthly_Inhand_Salary Num_Bank_Accounts Num_Credit_Card
Interest_Rate Num_of_Loan Delay_from_due_date Num_of_Delayed_Payment Changed_Credit_Limit
Num_Credit_Inquiries Outstanding_Debt Credit_Utilization_Ratio Credit_History_Age
Total_EMI_per_month Amount_invested_monthly Monthly_Balance""".split()
CAT = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
FIELDS = NUM + CAT
ENGINEERED = ["Debt_to_income", "EMI_to_salary", "Investment_to_salary"]
RANGES = {"Age": (18, 100), "Credit_Utilization_Ratio": (0, 100),
          "Num_Credit_Card": (0, None), "Num_Bank_Accounts": (0, None),
          "Annual_Income": (1, None), "Monthly_Inhand_Salary": (1, None),
          "Outstanding_Debt": (0, None), "Total_EMI_per_month": (0, None),
          "Credit_History_Age": (0, None), "Interest_Rate": (0, 100),
          "Num_of_Loan": (0, None), "Amount_invested_monthly": (0, None),
          "Num_Credit_Inquiries": (0, None), "Num_of_Delayed_Payment": (0, None)}


def raw_fields(frame):
    missing = sorted(set(FIELDS) - set(frame.columns))
    if missing:
        raise ValueError("Colonnes requises absentes : " + ", ".join(missing))
    return frame[FIELDS].copy()


def sanitize(frame, ratios=True):
    result = raw_fields(frame)
    for name in NUM:
        value = result[name].astype("string").str.strip().str.rstrip("_")
        if name == "Credit_History_Age":
            years = value.str.extract(r"(\d+) Years?")[0]
            months = value.str.extract(r"(\d+) Months?")[0]
            parsed = pd.to_numeric(years) * 12 + pd.to_numeric(months)
            value = value.where(parsed.isna(), parsed.astype("string"))
        result[name] = pd.to_numeric(value, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        if name in RANGES:
            low, high = RANGES[name]
            result[name] = result[name].where(result[name].ge(low))
            if high is not None:
                result[name] = result[name].where(result[name].le(high))
    for name in CAT:
        value = result[name].astype("string").str.strip()
        valid = value.str.contains(r"[A-Za-z]", na=False) & ~value.str.lower().isin(["unknown", "inconnu", "nan"])
        result[name] = value.where(valid).astype(object).where(valid, np.nan)
    if ratios:
        result["Debt_to_income"] = result.Outstanding_Debt / result.Annual_Income
        result["EMI_to_salary"] = result.Total_EMI_per_month / result.Monthly_Inhand_Salary
        result["Investment_to_salary"] = result.Amount_invested_monthly / result.Monthly_Inhand_Salary
    if ratios:
        result[ENGINEERED] = result[ENGINEERED].replace([np.inf, -np.inf], np.nan)
    return result


class FinancialFields(TransformerMixin, BaseEstimator):
    def __init__(self, ratios=True):
        self.ratios = ratios

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return sanitize(X, self.ratios)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FIELDS + (ENGINEERED if self.ratios else []), dtype=object)


class QuantileClip(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.limits_ = np.quantile(X, [0.005, 0.995], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, *self.limits_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def pipeline(estimator, ratios=True):
    numerical = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileClip(), StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Manquant", keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
    )
    columns = ColumnTransformer([
        ("num", numerical, NUM + (ENGINEERED if ratios else [])),
        ("cat", categorical, CAT),
    ])
    return make_pipeline(FinancialFields(ratios), columns, VarianceThreshold(), estimator)


def load_panel(path=DATA):
    panel = pd.read_csv(path, low_memory=False)
    required = FIELDS + [GROUP, TARGET, "Month"]
    missing = sorted(set(required) - set(panel.columns))
    if missing:
        raise ValueError("Schéma incomplet : " + ", ".join(missing))
    panel = panel[required].drop_duplicates().reset_index(drop=True)
    if (panel[GROUP].isna().any() or set(panel[TARGET]) != set(LABELS)
            or not panel.Month.isin(MONTHS).all()):
        raise ValueError("Identifiants, mois ou étiquettes invalides")
    if panel.duplicated([GROUP, "Month"]).any():
        raise ValueError("Plusieurs observations distinctes pour un même client-mois")
    return panel
