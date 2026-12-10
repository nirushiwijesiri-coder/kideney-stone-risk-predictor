from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/model_features.parquet")
MODEL_DIR = Path("models")

FEATURE_COLS = [
    "age_years",
    "sex_code",
    "bmi",
    "waist_cm",
    "serum_calcium_mg_dl",
    "serum_creatinine_mg_dl",
    "serum_uric_acid_mg_dl",
    "bun_mg_dl",
    "serum_glucose_mg_dl",
    "serum_phosphorus_mg_dl",
]


def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    probs = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)
    brier = brier_score_loss(y_test, probs)
    print(f"\n=== {name} ===")
    print(f"ROC-AUC : {roc:.4f}")
    print(f"PR-AUC  : {pr:.4f}")
    print(f"Brier   : {brier:.4f}")


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    log_reg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    hgb = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(random_state=42)),
    ])

    log_reg.fit(X_train, y_train)
    hgb.fit(X_train, y_train)

    evaluate_model("Logistic Regression (Baseline)", log_reg, X_test, y_test)
    evaluate_model("HistGradientBoostingClassifier", hgb, X_test, y_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(hgb, MODEL_DIR / "hgb_baseline.joblib")
    print(f"\nSaved model pipeline to {MODEL_DIR / 'hgb_baseline.joblib'}")


if __name__ == "__main__":
    main()