"""Общие функции подготовки данных, разбиения, оценки и визуализации (Вариант 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import plot_tree

SEED = 42
TIME_COLS = ["order_time", "offer_time", "assign_time", "arrive_time", "trip_time"]
LEAKAGE_COLS = ["id_order", "assign_time", "arrive_time", "trip_time"]
TARGET_COL = "flag_trip"


def haversine_km(lat1, lon1, lat2, lon2):
    """Расстояние по формуле гаверсинусов (в км)."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_taxi_data(csv_path: str = "data/taxi_data.csv", filter_offered: bool = True) -> pd.DataFrame:
    """Загрузка и первичная очистка датасета taxi_data.csv."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[TARGET_COL]).copy()
    for col in TIME_COLS:
        df[col] = pd.to_datetime(df[col], format="%d.%m.%Y,%H:%M:%S", errors="coerce")
    if filter_offered:
        df = df[df["offer_time"].notna()].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df.reset_index(drop=True)


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создание признаков, доступных строго в момент получения оффера (без утечки)."""
    out = pd.DataFrame(index=df.index)
    wait_min = (df["offer_time"] - df["order_time"]).dt.total_seconds() / 60.0
    out["wait_offer_min"] = wait_min
    out["wait_offer_log1p"] = np.log1p(np.maximum(wait_min, 0.0))
    out["is_delayed_offer"] = (wait_min >= 60.0).astype(int)
    out["order_hour"] = df["order_time"].dt.hour
    out["offer_hour"] = df["offer_time"].dt.hour
    out["order_dow"] = df["order_time"].dt.dayofweek
    out["offer_dow"] = df["offer_time"].dt.dayofweek
    out["is_weekend_offer"] = (df["offer_time"].dt.dayofweek >= 5).astype(int)
    out["is_rush_hour"] = df["offer_time"].dt.hour.isin([7, 8, 9, 17, 18, 19]).astype(int)
    out["offer_hour_sin"] = np.sin(2.0 * np.pi * df["offer_time"].dt.hour / 24.0)
    out["offer_hour_cos"] = np.cos(2.0 * np.pi * df["offer_time"].dt.hour / 24.0)
    out["lat"] = df["lat"].astype(float)
    out["long"] = df["long"].astype(float)
    out["city"] = df["city"].astype(str)
    return out


def add_city_center_distance(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Расчёт расстояния до медианного центра города строго по train."""
    tr, te = X_train.copy(), X_test.copy()
    centers = tr.groupby("city")[["lat", "long"]].median()
    for part in (tr, te):
        clat = part["city"].map(centers["lat"]).fillna(tr["lat"].median())
        clon = part["city"].map(centers["long"]).fillna(tr["long"].median())
        part["dist_to_center_km"] = haversine_km(part["lat"], part["long"], clat, clon)
    return tr, te


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = SEED):
    """Стратифицированное разбиение train/test до любой предобработки."""
    X = build_base_features(df)
    y = df[TARGET_COL].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_test = add_city_center_distance(X_train, X_test)
    return X_train, X_test, y_train, y_test


def build_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    """ColumnTransformer: числовые признаки как есть, city -> OneHotEncoder."""
    cat_cols = ["city"]
    num_cols = [c for c in X_sample.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def evaluate(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Расчёт всех целевых метрик классификации."""
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    rec_pos = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_neg = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(rec_pos),
        "recall_neg": float(rec_neg),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "gmean": float(np.sqrt(rec_pos * rec_neg)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def render_tree(model, feature_names: list[str], save_path: str | None = None):
    """Визуализация дерева решений."""
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["No trip (0)", "Trip (1)"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_confusion(y_true, y_pred, title: str = "Матрица ошибок", save_path: str | None = None):
    """Построение матрицы ошибок."""
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Нет (0)", "Поездка (1)"], cmap="YlGnBu", ax=ax, colorbar=False
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
