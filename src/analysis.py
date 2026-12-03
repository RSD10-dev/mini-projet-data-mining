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
    """Tests transversaux sur janvier, une observation par client.

    Shapiro-Wilk est exécuté sur un échantillon déterministe plafonné à 5 000
    observations par classe (limite pratique du test). Mann-Whitney est appliqué
    aux comparaisons deux à deux et les p-values de l'ensemble sont corrigées
    par Benjamini-Hochberg.
    """
    jan = train.loc[train.Month.eq(MONTHS[0])].copy()
    if jan[GROUP].duplicated().any():
        raise ValueError("Le plan transversal exige un seul enregistrement par client")
    cleaned = sanitize(jan)
    cleaned[TARGET] = jan[TARGET]
    results = []

    # Comparaisons globales de distributions entre les trois classes.
    for feature in ["Outstanding_Debt", "Delay_from_due_date", "Credit_Utilization_Ratio"]:
        samples = [cleaned.loc[cleaned[TARGET].eq(label), feature].dropna() for label in LABELS]
        samples = [x for x in samples if len(x) > 0]
        if len(samples) >= 2:
            test = stats.kruskal(*samples)
            n = sum(map(len, samples))
            eta_h = max(0., (float(test.statistic) - len(samples) + 1) / max(n - len(samples), 1))
            results.append(dict(feature=feature, test="Kruskal-Wallis", comparison="Trois classes",
                n=n, df=len(samples)-1, statistic=float(test.statistic), p=float(test.pvalue),
                effect=min(1., eta_h), effect_name="eta2_H", min_expected=np.nan,
                h0="Les distributions sont identiques entre les classes.",
                h1="Au moins une classe présente une distribution différente."))

    # Normalité : test effectué par variable et classe sur un échantillon reproductible.
    for feature in ["Outstanding_Debt", "Delay_from_due_date", "Credit_Utilization_Ratio"]:
        for label in LABELS:
            values = cleaned.loc[cleaned[TARGET].eq(label), feature].dropna()
            if len(values) >= 3:
                sample = values.sample(min(len(values), 5000), random_state=42)
                if sample.nunique() > 1:
                    test = stats.shapiro(sample)
                    results.append(dict(feature=feature, test="Shapiro-Wilk", comparison=str(label),
                        n=len(sample), df=np.nan, statistic=float(test.statistic), p=float(test.pvalue),
                        effect=np.nan, effect_name="Non applicable", min_expected=np.nan,
                        h0="La distribution de la variable est normale.",
                        h1="La distribution de la variable s'écarte de la normalité."))

    # Comparaisons deux à deux : U de Mann-Whitney et effet rank-biserial.
    for feature in ["Outstanding_Debt", "Delay_from_due_date", "Credit_Utilization_Ratio"]:
        for i, left in enumerate(LABELS):
            for right in LABELS[i+1:]:
                a = cleaned.loc[cleaned[TARGET].eq(left), feature].dropna()
                b = cleaned.loc[cleaned[TARGET].eq(right), feature].dropna()
                if len(a) and len(b):
                    test = stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
                    effect = 1. - (2. * float(test.statistic) / (len(a) * len(b)))
                    results.append(dict(feature=feature, test="Mann-Whitney U", comparison=f"{left} vs {right}",
                        n=len(a)+len(b), df=np.nan, statistic=float(test.statistic), p=float(test.pvalue),
                        effect=float(effect), effect_name="Rank-biserial", min_expected=np.nan,
                        h0="Les distributions des deux groupes sont identiques.",
                        h1="Les distributions des deux groupes diffèrent."))

    # Association entre variables catégorielles et classe.
    for feature in ["Payment_of_Min_Amount", "Occupation"]:
        counts = cleaned[feature].value_counts()
        pooled = cleaned[feature].where(cleaned[feature].isin(counts[counts >= 50].index), "Rare")
        table = pd.crosstab(pooled.where(cleaned[feature].notna()), cleaned[TARGET])
        if table.shape[0] >= 2 and table.shape[1] >= 2:
            chi2, pvalue, df, expected = stats.chi2_contingency(table)
            n = int(table.to_numpy().sum())
            valid = bool(expected.min() >= 5)
            cramers_v = np.sqrt(chi2 / (n * (min(table.shape)-1))) if n else np.nan
            results.append(dict(feature=feature, test="Khi-deux", comparison="Variable vs classe",
                n=n, df=int(df), statistic=float(chi2), p=float(pvalue) if valid else np.nan,
                effect=float(cramers_v), effect_name="V de Cramér", min_expected=float(expected.min()),
                h0="La variable catégorielle et la classe sont indépendantes.",
                h1="La variable catégorielle et la classe sont associées."))

    result = pd.DataFrame(results)
    valid = result.p.notna()
    result["p_bh"] = np.nan
    result.loc[valid, "p_bh"] = bh(result.loc[valid, "p"])
    result["decision_fdr_05"] = np.where(result.p_bh.isna(), "Conditions non vérifiées",
        np.where(result.p_bh < .05, "Rejet H0", "H0 non rejetée"))
    return result
