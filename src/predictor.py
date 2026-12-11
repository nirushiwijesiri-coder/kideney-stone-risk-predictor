from pathlib import Path
import joblib
import pandas as pd
from src.schema import FEATURE_COLS, records_to_feature_df

DEFAULT_MODEL_PATH = Path("models/hgb_baseline.joblib")


class KidneyStoneRiskPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, version: str = "hgb-baseline-v1"):
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {model_path}")
        self.model = joblib.load(model_path)
        self.version = version

    @staticmethod
    def _risk_band(prob: float) -> str:
        if prob < 0.10:
            return "low"
        if prob < 0.25:
            return "moderate"
        return "elevated"

    def predict_dataframe(self, raw_df: pd.DataFrame) -> list[dict]:
        X = records_to_feature_df(raw_df)
        probs = self.model.predict_proba(X)[:, 1]
        results = []
        for idx, p in enumerate(probs):
            prob_float = float(p)
            results.append({
                "row_index": idx,
                "risk_probability": round(prob_float, 4),
                "risk_percentage": round(prob_float * 100, 2),
                "risk_band": self._risk_band(prob_float),
                "model_version": self.version,
                "disclaimer": "Informational risk estimate only; not a medical diagnosis.",
            })
        return results