from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field

FEATURE_COLS: list[str] = [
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


class HealthRecordInput(BaseModel):
    age_years: float = Field(..., ge=18, le=120, description="Age in years")
    sex_code: int = Field(..., description="1 = Male, 2 = Female")
    bmi: Optional[float] = Field(None, ge=10.0, le=100.0)
    waist_cm: Optional[float] = Field(None, ge=30.0, le=250.0)
    serum_calcium_mg_dl: Optional[float] = Field(None, ge=2.0, le=20.0)
    serum_creatinine_mg_dl: Optional[float] = Field(None, ge=0.1, le=25.0)
    serum_uric_acid_mg_dl: Optional[float] = Field(None, ge=0.5, le=25.0)
    bun_mg_dl: Optional[float] = Field(None, ge=1.0, le=200.0)
    serum_glucose_mg_dl: Optional[float] = Field(None, ge=20.0, le=1000.0)
    serum_phosphorus_mg_dl: Optional[float] = Field(None, ge=0.5, le=15.0)


def records_to_feature_df(df: pd.DataFrame) -> pd.DataFrame:
    """Align an uploaded DataFrame to FEATURE_COLS, adding missing optional columns as NaN."""
    aligned = pd.DataFrame(index=df.index)
    for col in FEATURE_COLS:
        if col in df.columns:
            aligned[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            aligned[col] = float("nan")
    return aligned[FEATURE_COLS]