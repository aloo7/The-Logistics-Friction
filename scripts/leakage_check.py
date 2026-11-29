"""Check how duplicate rows affect the team's model comparison.

Run from the repository root:

    python scripts/leakage_check.py

What it does:

1. Reads data/processed/final_dataset.zip directly (no manual unzip).
2. Counts exact duplicate rows. The feature pipeline joins order_items onto
   orders, so an order with several items becomes several rows; when those
   items are the same product, the rows are identical.
3. Splits the rows exactly as ".py files/model_comparison.py" does
   (test_size=0.2, random_state=42, stratify on is_delayed) and counts the
   test rows whose exact feature vector also appears in the training split.
4. Trains that script's XGBoost configuration twice and scores it on the
   held-out split: once on the original rows, once after drop_duplicates().
5. On the original split, also scores the same model separately on the test
   rows that have an identical twin in training and on those that do not,
   which isolates the leak from the smaller test set that deduplication gives.

Writes results/leakage_check.json (or the path given with --output).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import time
from pathlib import Path

import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "processed" / "final_dataset.zip"
SETTINGS_PATH = REPO_ROOT / ".py files" / "settings.py"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "leakage_check.json"

# Same split as ".py files/model_comparison.py".
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_team_settings():
    """Import the team's settings.py from the folder named '.py files'."""
    spec = importlib.util.spec_from_file_location("team_settings", SETTINGS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def feature_columns(df: pd.DataFrame, base_features: list[str]) -> list[str]:
    """FEATURES plus state and category dummies, built as in model_comparison.py."""
    state_cols = [
        c for c in df.columns if c.startswith("customer_state_") or c.startswith("seller_state_")
    ]
    category_cols = [c for c in df.columns if c.startswith("category_group_")]
    return base_features + state_cols + category_cols


def prepare(df: pd.DataFrame, features: list[str], target: str):
    x = df[features].copy()
    bool_cols = x.select_dtypes(bool).columns
    x[bool_cols] = x[bool_cols].astype(int)
    return x, df[target].copy()


def split(x: pd.DataFrame, y: pd.Series):
    return train_test_split(x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def seen_in_train(x_train: pd.DataFrame, x_test: pd.DataFrame) -> list[bool]:
    """For each test row: is its exact feature vector also a training row?"""
    train_rows = set(map(tuple, x_train.to_numpy().tolist()))
    return [row in train_rows for row in map(tuple, x_test.to_numpy().tolist())]


def team_xgboost(y_train: pd.Series) -> XGBClassifier:
    """XGBoost hyperparameters copied from model_comparison.py, plus n_jobs=2."""
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=neg / pos,
        random_state=42,
        eval_metric="logloss",
        verbosity=0,
        n_jobs=2,
    )


def evaluate(df: pd.DataFrame, features: list[str], target: str, by_twin: bool = False) -> dict:
    x, y = prepare(df, features, target)
    x_train, x_test, y_train, y_test = split(x, y)
    mask = pd.Series(seen_in_train(x_train, x_test), index=x_test.index)
    seen = int(mask.sum())
    model = team_xgboost(y_train)
    model.fit(x_train, y_train)
    prob = pd.Series(model.predict_proba(x_test)[:, 1], index=x_test.index)
    out = {
        "rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "test_base_rate": round(float(y_test.mean()), 4),
        "test_rows_with_feature_vector_in_train": seen,
        "test_share_with_feature_vector_in_train": round(seen / len(x_test), 4),
        "xgboost_roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        "xgboost_pr_auc": round(float(average_precision_score(y_test, prob)), 4),
    }
    if by_twin:
        # The same model and the same split, scored separately on the test rows that have
        # an identical twin in training and on those that do not. This separates the effect
        # of the leak from the effect of removing rows, which also shrinks the test set.
        for name, part in (("with_twin", mask), ("without_twin", ~mask)):
            out[f"test_base_rate_{name}"] = round(float(y_test[part].mean()), 4)
            out[f"xgboost_roc_auc_{name}"] = round(float(roc_auc_score(y_test[part], prob[part])), 4)
            out[f"xgboost_pr_auc_{name}"] = round(
                float(average_precision_score(y_test[part], prob[part])), 4
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"where to write the JSON results (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)})",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    settings = load_team_settings()
    df = pd.read_csv(DATASET_PATH)  # pandas reads the single CSV inside the zip
    features = feature_columns(df, list(settings.FEATURES))

    duplicated = df.duplicated()
    duplicates = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(duplicated.sum()),
        "duplicate_share": round(float(duplicated.mean()), 4),
        "duplicate_rows_from_multi_item_orders": int((df.loc[duplicated, "total_items"] >= 2).sum()),
    }
    original = evaluate(df, features, settings.TARGET, by_twin=True)
    deduplicated = evaluate(df.drop_duplicates(), features, settings.TARGET)
    elapsed = time.perf_counter() - started

    results = {
        "dataset": str(DATASET_PATH.relative_to(REPO_ROOT)),
        "features": len(features),
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratify": settings.TARGET},
        "duplicates": duplicates,
        "original_split": original,
        "after_drop_duplicates": deduplicated,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "runtime_seconds": round(elapsed, 1),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset    : {results['dataset']} ({duplicates['rows']:,} rows, {len(features)} features)")
    print(
        f"Duplicates : {duplicates['duplicate_rows']:,} rows ({duplicates['duplicate_share']:.1%}), "
        f"{duplicates['duplicate_rows_from_multi_item_orders']:,} of them from orders with 2+ items"
    )
    print()
    header = f"{'':<36}{'original split':>16}{'after dedup':>14}"
    print(header)
    print("-" * len(header))
    rows = [
        ("rows", "rows", "{:,}"),
        ("test rows", "test_rows", "{:,}"),
        ("test rows also in train (features)", "test_rows_with_feature_vector_in_train", "{:,}"),
        ("share of test rows also in train", "test_share_with_feature_vector_in_train", "{:.1%}"),
        ("test base rate (delayed)", "test_base_rate", "{:.1%}"),
        ("XGBoost ROC-AUC", "xgboost_roc_auc", "{:.4f}"),
        ("XGBoost PR-AUC", "xgboost_pr_auc", "{:.4f}"),
    ]
    for label, key, fmt in rows:
        print(f"{label:<36}{fmt.format(original[key]):>16}{fmt.format(deduplicated[key]):>14}")
    print()
    print("Original split, same model, test rows split by whether they have a twin in train:")
    print(f"{'':<36}{'with twin':>16}{'without twin':>14}")
    for label, stem, fmt in (
        ("test base rate (delayed)", "test_base_rate", "{:.1%}"),
        ("XGBoost ROC-AUC", "xgboost_roc_auc", "{:.4f}"),
        ("XGBoost PR-AUC", "xgboost_pr_auc", "{:.4f}"),
    ):
        a, b = original[f"{stem}_with_twin"], original[f"{stem}_without_twin"]
        print(f"{label:<36}{fmt.format(a):>16}{fmt.format(b):>14}")
    print()
    print(f"Wrote {args.output} in {elapsed:.1f} s")


if __name__ == "__main__":
    main()
