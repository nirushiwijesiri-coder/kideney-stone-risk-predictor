from pathlib import Path
import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from src.schema import FEATURE_COLS

DATA_PATH = Path("data/processed/model_features.parquet")
MODEL_PATH = Path("models/hgb_baseline.joblib")


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df["target"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(MODEL_PATH)
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "roc_auc_drop_mean": result.importances_mean,
        "roc_auc_drop_std": result.importances_std,
    }).sort_values("roc_auc_drop_mean", ascending=False)

    print("=== Global Permutation Importance (ROC-AUC drop when shuffled) ===")
    print(importance_df.to_string(index=False))


if __name__ == "__main__":
    main()