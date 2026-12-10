from pathlib import Path
import pandas as pd

IN_PATH = Path("data/processed/nhanes_kidney_stones.parquet")
OUT_PATH = Path("data/processed/model_features.parquet")

# Map raw NHANES column names -> clean feature names
COLUMN_MAP = {
    "SEQN": "seqn",
    "RIDAGEYR": "age_years",
    "RIAGENDR": "sex_code",
    "BMXBMI": "bmi",
    "BMXWAIST": "waist_cm",
    "LBXSCA": "serum_calcium_mg_dl",
    "LBXSCR": "serum_creatinine_mg_dl",
    "LBXSUA": "serum_uric_acid_mg_dl",
    "LBXSBU": "bun_mg_dl",
    "LBXSGL": "serum_glucose_mg_dl",
    "LBXSPH": "serum_phosphorus_mg_dl",
    "target": "target",
}


def main() -> None:
    df = pd.read_parquet(IN_PATH)

    missing_cols = [col for col in COLUMN_MAP if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    clean_df = df[list(COLUMN_MAP.keys())].rename(columns=COLUMN_MAP).copy()

    # Ensure numeric types
    for col in clean_df.columns:
        if col != "seqn":
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

    # Drop any rows missing target or core demographics
    clean_df = clean_df.dropna(subset=["target", "age_years", "sex_code"]).copy()
    clean_df["target"] = clean_df["target"].astype(int)
    clean_df["sex_code"] = clean_df["sex_code"].astype(int)

    feature_cols = [c for c in clean_df.columns if c not in ("seqn", "target")]
    missing_pct = (clean_df[feature_cols].isna().mean() * 100).sort_values(ascending=False)

    print(f"Clean modeling rows: {len(clean_df)}")
    print(f"Target positive rate: {clean_df['target'].mean():.2%}")
    print("\nFeature missingness (%):")
    print(missing_pct.round(2))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved clean feature table to {OUT_PATH}")


if __name__ == "__main__":
    main()