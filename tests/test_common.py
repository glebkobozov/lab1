"""Юнит-тесты для src/common.py и src/metrics.py."""
import numpy as np
import pandas as pd

from src.common import add_city_center_distance, build_base_features, evaluate, haversine_km
from src.metrics import entropy, gini, information_gain


def test_haversine_zero():
    assert np.isclose(haversine_km(55.75, 37.61, 55.75, 37.61), 0.0, atol=1e-6)


def test_entropy_and_gini_bounds():
    y_pure = np.zeros(10, dtype=int)
    y_bal = np.array([0, 1] * 5)
    assert np.isclose(entropy(y_pure), 0.0, atol=1e-6)
    assert np.isclose(gini(y_pure), 0.0, atol=1e-6)
    assert np.isclose(entropy(y_bal), 1.0, atol=1e-4)
    assert np.isclose(gini(y_bal), 0.5, atol=1e-6)


def test_information_gain_perfect_split():
    y = np.array([0, 0, 1, 1])
    ig = information_gain(y, np.array([True, True, False, False]))
    assert np.isclose(ig, 1.0, atol=1e-4)


def test_no_leakage_columns_in_features():
    df = pd.DataFrame({
        "id_order": [1, 2],
        "order_time": pd.to_datetime(["2025-05-20 10:00:00", "2025-05-20 11:00:00"]),
        "offer_time": pd.to_datetime(["2025-05-20 10:05:00", "2025-05-20 11:10:00"]),
        "assign_time": pd.to_datetime(["2025-05-20 10:06:00", pd.NaT]),
        "arrive_time": pd.to_datetime(["2025-05-20 10:15:00", pd.NaT]),
        "trip_time": pd.to_datetime(["2025-05-20 10:30:00", pd.NaT]),
        "city": ["Москва", "Казань"],
        "lat": [55.75, 55.79],
        "long": [37.61, 49.12],
    })
    feats = build_base_features(df)
    for bad in ("id_order", "assign_time", "arrive_time", "trip_time"):
        assert bad not in feats.columns


def test_evaluate_returns_expected_keys():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.4, 0.6, 0.9])
    res = evaluate(y_true, y_proba)
    for k in ("accuracy", "precision", "recall", "f1", "gmean", "roc_auc"):
        assert k in res
    assert np.isclose(res["roc_auc"], 1.0)
