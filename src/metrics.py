"""Вспомогательные метрики: энтропия, IG, OOB ROC-AUC, G-mean, важность признаков."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import recall_score, roc_auc_score


def entropy(y) -> float:
    """Энтропия Шеннона (основание 2)."""
    y = np.asarray(y)
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p + 1e-12)))


def gini(y) -> float:
    """Индекс Джини."""
    y = np.asarray(y)
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p ** 2))


def information_gain(y_parent, mask_left) -> float:
    """Информационный выигрыш (Information Gain) для бинарного разбиения."""
    y_parent = np.asarray(y_parent)
    mask_left = np.asarray(mask_left, dtype=bool)
    n = len(y_parent)
    nl = mask_left.sum()
    nr = n - nl
    if nl == 0 or nr == 0:
        return 0.0
    return float(entropy(y_parent) - (nl / n) * entropy(y_parent[mask_left]) - (nr / n) * entropy(y_parent[~mask_left]))


def gmean_score(y_true, y_pred) -> float:
    rec_pos = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_neg = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    return float(np.sqrt(rec_pos * rec_neg))


def oob_roc_auc(rf_pipeline, y_train) -> float:
    """OOB ROC-AUC для RandomForestClassifier внутри Pipeline."""
    rf = rf_pipeline.named_steps["clf"]
    if not hasattr(rf, "oob_decision_function_"):
        raise ValueError("RandomForest должен быть обучен с oob_score=True")
    proba = rf.oob_decision_function_[:, 1]
    valid = ~np.isnan(proba)
    return float(roc_auc_score(np.asarray(y_train)[valid], proba[valid]))


def compare_mdi_and_permutation(pipe, X_test, y_test, feature_names: list[str], seed: int = 42) -> pd.DataFrame:
    """Сравнение встроенной важности (MDI/gain) и перестановочной важности."""
    clf = pipe.named_steps["clf"]
    mdi = clf.feature_importances_
    perm = permutation_importance(pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=seed)
    return pd.DataFrame({
        "feature": feature_names[:len(mdi)],
        "mdi_importance": mdi,
        "perm_mean": perm.importances_mean[:len(mdi)],
        "perm_std": perm.importances_std[:len(mdi)],
    }).sort_values("mdi_importance", ascending=False).reset_index(drop=True)
