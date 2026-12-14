"""Optional same-origin browser demo, independent of the glasses session."""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .model import ARSL_DIR, Classifier, Prediction


class SequencePayload(BaseModel):
    sequence: list[list[float]]


app = FastAPI(title="Sign2Text ArSL API")
model = Classifier()


@app.get("/health")
def health_check():
    return {"status": "ok", "device": "cpu"}


@app.post("/predict")
def predict(payload: SequencePayload) -> Prediction:
    try:
        return model.predict(payload.sequence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


app.mount("/", StaticFiles(directory=ARSL_DIR / "frontend", html=True), name="frontend")
