"""Модели для варианта 2: Decision Tree, Random Forest, LightGBM, Soft Voting."""
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError("Установите lightgbm: pip install -r requirements.txt") from exc


def make_decision_tree(preprocessor, max_depth=3, min_samples_leaf=20, criterion="gini", seed=42):
    return Pipeline([
        ("prep", preprocessor),
        ("clf", DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
            random_state=seed,
        )),
    ])


def make_random_forest(preprocessor, n_estimators=200, max_depth=8, min_samples_leaf=10, seed=42):
    return Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            oob_score=True,
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def make_lightgbm(preprocessor, n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, seed=42):
    return Pipeline([
        ("prep", preprocessor),
        ("clf", LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )),
    ])


def make_voting(preprocessor, weights=(0.45, 0.55), seed=42):
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=10, n_jobs=-1, random_state=seed
    )
    lgb = LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8, random_state=seed, verbose=-1
    )
    return Pipeline([
        ("prep", preprocessor),
        ("clf", VotingClassifier(
            estimators=[("rf", rf), ("lgb", lgb)],
            voting="soft",
            weights=list(weights),
        )),
    ])
