from pathlib import Path
import pandas as pd
import pyreadstat

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/nhanes_kidney_stones.parquet")


def read_xpt(filename: str) -> pd.DataFrame:
    df, _ = pyreadstat.read_xport(RAW_DIR / filename)
    if "SEQN" in df.columns:
        df["SEQN"] = df["SEQN"].astype("int64")
    return df


def main() -> None:
    demo = read_xpt("DEMO_J.XPT")
    kiq = read_xpt("KIQ_U_J.XPT")
    bmx = read_xpt("BMX_J.XPT")
    biopro = read_xpt("BIOPRO_J.XPT")

    df = (
        demo.merge(kiq[["SEQN", "KIQ026"]], on="SEQN", how="inner")
        .merge(bmx, on="SEQN", how="left")
        .merge(biopro, on="SEQN", how="left")
    )

    df = df[(df["RIDAGEYR"] >= 20) & (df["KIQ026"].isin([1.0, 2.0]))].copy()
    df["target"] = (df["KIQ026"] == 1.0).astype(int)

    print(f"Total adult rows with valid KIQ026: {len(df)}")
    print(f"Kidney stone positive rate: {df['target'].mean():.2%}")

    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    print("\nTop 10 columns by missing %:")
    print(missing_pct.head(10).round(1))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved dataset to {OUT_PATH}")


if __name__ == "__main__":
    main()
