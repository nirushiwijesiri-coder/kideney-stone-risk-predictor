from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import pandas as pd
from src.predictor import KidneyStoneRiskPredictor
from src.schema import HealthRecordInput

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

app = FastAPI(title="Kidney Stone Risk Estimator API", version="0.1.0")
predictor = KidneyStoneRiskPredictor()


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": predictor.version}


@app.post("/predict/record")
def predict_record(record: HealthRecordInput) -> dict:
    df = pd.DataFrame([record.model_dump()])
    return predictor.predict_dataframe(df)[0]


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    content = await file.read()
    try:
        df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

    predictions = predictor.predict_dataframe(df)
    return {"count": len(predictions), "predictions": predictions}