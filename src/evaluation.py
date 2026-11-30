"""Métriques multiclasses et bootstrap par client."""
import numpy as np
import pandas as pd
from sklearn import metrics as m
from src.preprocessing import LABELS


def pr_auc_macro(y, p):
    scores = []
    for i, label in enumerate(LABELS):
        precision, recall, _ = m.precision_recall_curve(np.asarray(y) == label, p[:, i])
        scores.append(m.auc(recall, precision))
    return float(np.mean(scores))


def indicators(y, pred, p):
    binary = np.column_stack([np.asarray(y) == label for label in LABELS])
    result = {
        "accuracy": m.accuracy_score(y, pred),
        "balanced_accuracy": m.balanced_accuracy_score(y, pred),
        "roc_auc_ovr": m.roc_auc_score(binary, p, average="macro"),
        "pr_auc_macro": pr_auc_macro(y, p),
        "average_precision_macro": m.average_precision_score(binary, p, average="macro"),
        "brier_multiclass": np.square(p - binary).sum(axis=1).mean(),
        "log_loss": m.log_loss(y, p, labels=LABELS),
        "mcc": m.matthews_corrcoef(y, pred), "kappa": m.cohen_kappa_score(y, pred),
    }
    for avg in ("macro", "weighted"):
        precision, recall, f1, _ = m.precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        result.update({f"precision_{avg}": precision, f"recall_{avg}": recall, f"f1_{avg}": f1})
    return result


def curve_points(y, p):
    for col, label in enumerate(LABELS):
        truth = np.asarray(y) == label
        fpr, tpr, _ = m.roc_curve(truth, p[:, col])
        precision, recall, _ = m.precision_recall_curve(truth, p[:, col])
        for name, x, value in [("ROC", fpr, tpr), ("PR", recall, precision)]:
            indices = np.unique(np.linspace(0, len(x) - 1, min(len(x), 400)).astype(int))
            yield pd.DataFrame({"class": label, "curve": name, "x": x[indices], "y": value[indices]})
        bins = pd.cut(p[:, col], np.linspace(0, 1, 11), include_lowest=True)
        yield (pd.DataFrame({"bin": bins, "x": p[:, col], "y": truth})
               .groupby("bin", observed=True)[["x", "y"]].mean().reset_index(drop=True)
               .assign(curve="Calibration", **{"class": label}))


def group_ci(y, pred, groups, reps, seed):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    _, idx = np.unique(groups, return_inverse=True)
    matrices = np.zeros((idx.max() + 1, 3, 3), dtype=int)
    for i, label in enumerate(LABELS):
        for j, prediction in enumerate(LABELS):
            mask = (y == label) & (pred == prediction)
            matrices[:, i, j] = np.bincount(idx[mask], minlength=len(matrices))
    samples = []
    for _ in range(reps):
        cm = matrices[rng.integers(len(matrices), size=len(matrices))].sum(axis=0)
        denom = cm.sum(axis=0) + cm.sum(axis=1)
        samples.append(np.divide(2 * cm.diagonal(), denom, out=np.zeros(3), where=denom != 0).mean())
    return np.quantile(samples, [.025, .975])
