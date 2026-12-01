"""EDA descriptive et tests transversaux sur clients distincts."""
import numpy as np
import pandas as pd
from scipy import stats
from src.preprocessing import CAT, GROUP, LABELS, MONTHS, NUM, TARGET, sanitize


def quality(panel):
    cleaned = sanitize(panel, ratios=False)
    return pd.DataFrame({
        "observed_missing_pct": panel[NUM + CAT].isna().mean() * 100,
        "semantic_missing_pct": cleaned.isna().mean() * 100,
    })


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(1, adjusted[np.argsort(order)])


def statistical_tests(train):
    """Ancre fixée au premier mois théorique, sans choisir la classe par client."""
    jan = train.loc[train.Month.eq(MONTHS[0])].copy()
    if jan[GROUP].duplicated().any():
        raise ValueError("Le plan transversal exige un seul enregistrement par client")
    cleaned = sanitize(jan)
    cleaned[TARGET] = jan[TARGET]
    results = []
    for feature in ["Outstanding_Debt", "Delay_from_due_date", "Credit_Utilization_Ratio"]:
        samples = [cleaned.loc[cleaned[TARGET].eq(label), feature].dropna() for label in LABELS]
        test = stats.kruskal(*samples)
        n = sum(map(len, samples))
        results.append(dict(feature=feature, test="Kruskal-Wallis", n=n, df=len(samples) - 1, statistic=test.statistic,
                            p=test.pvalue, effect=max(0., (test.statistic - 2.) / (n - 3)),
                            effect_name="eta2_H", min_expected=np.nan))
    for feature in ["Payment_of_Min_Amount", "Occupation"]:
        counts = cleaned[feature].value_counts()
        pooled = cleaned[feature].where(cleaned[feature].isin(counts[counts >= 50].index), "Rare")
        table = pd.crosstab(pooled.where(cleaned[feature].notna()), cleaned[TARGET])
        chi2, p, df, expected = stats.chi2_contingency(table)
        n = table.to_numpy().sum()
        if expected.min() < 5:
            p = np.nan
        results.append(dict(feature=feature, test="Khi-deux", n=n, df=df, statistic=chi2, p=p,
                            effect=np.sqrt(chi2 / (n * (min(table.shape) - 1))),
                            effect_name="V de Cramér", min_expected=expected.min()))
    result = pd.DataFrame(results)
    valid = result.p.notna()
    result.loc[valid, "p_bh"] = bh(result.loc[valid, "p"])
    result["decision_fdr_05"] = np.where(result.p_bh.isna(), "Conditions non vérifiées",
                                        np.where(result.p_bh < .05, "Rejet H0", "H0 non rejetée"))
    return result
