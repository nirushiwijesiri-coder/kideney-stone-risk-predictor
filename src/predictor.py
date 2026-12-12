from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.schema import FEATURE_COLS, records_to_feature_df

DEFAULT_MODEL_PATH = Path("models/hgb_baseline.joblib")


class KidneyStoneRiskPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, version: str = "hgb-baseline-v1"):
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {model_path}")
        self.model = joblib.load(model_path)
        self.version = version
        self.medians = self._extract_medians()

    def _extract_medians(self) -> dict[str, float]:
        imputer = None
        if hasattr(self.model, "named_steps") and "imputer" in self.model.named_steps:
            imputer = self.model.named_steps["imputer"]
        if imputer is not None and hasattr(imputer, "statistics_"):
            return {
                col: float(val)
                for col, val in zip(FEATURE_COLS, imputer.statistics_)
            }
        return {col: 0.0 for col in FEATURE_COLS}

    @staticmethod
    def _risk_band(prob: float) -> str:
        if prob < 0.10:
            return "low"
        if prob < 0.25:
            return "moderate"
        return "elevated"

    def _explain_row(self, row_df: pd.DataFrame, base_prob: float, top_k: int = 4) -> list[dict]:
        """Estimate per-feature probability impact by comparing actual value vs. median baseline."""
        contributions = []
        for idx, col in enumerate(FEATURE_COLS):
            actual_val = row_df.iloc[0, idx]
            median_val = self.medians[col]

            # If input is already missing, setting it to median makes no change
            if pd.isna(actual_val) or np.isclose(float(actual_val), median_val, equal_nan=True):
                delta = 0.0
            else:
                counterfactual = row_df.copy()
                counterfactual.iloc[0, idx] = median_val
                cf_prob = float(self.model.predict_proba(counterfactual)[0, 1])
                delta = base_prob - cf_prob

            contributions.append({
                "feature": col,
                "value": None if pd.isna(actual_val) else round(float(actual_val), 4),
                "prob_impact": round(float(delta), 4),
                "direction": "increases_risk" if delta > 0.0005 else ("decreases_risk" if delta < -0.0005 else "neutral"),
            })

        contributions.sort(key=lambda item: abs(item["prob_impact"]), reverse=True)
        return contributions[:top_k]

    def predict_dataframe(self, raw_df: pd.DataFrame) -> list[dict]:
        X = records_to_feature_df(raw_df)
        probs = self.model.predict_proba(X)[:, 1]
        results = []
        for idx, p in enumerate(probs):
            prob_float = float(p)
            row_df = X.iloc[[idx]]
            top_factors = self._explain_row(row_df, prob_float, top_k=4)
            results.append({
                "row_index": idx,
                "risk_probability": round(prob_float, 4),
                "risk_percentage": round(prob_float * 100, 2),
                "risk_band": self._risk_band(prob_float),
                "top_factors": top_factors,
                "model_version": self.version,
                "disclaimer": "Informational risk estimate only; not a medical diagnosis.",
            })
        return results