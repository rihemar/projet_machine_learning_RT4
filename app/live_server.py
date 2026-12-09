"""Interface web temps réel : la viralité d'un texte est prédite pendant la saisie.

    python -m app.live_server            puis ouvrir http://127.0.0.1:8000
    python -m app.live_server --port 8080
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predictor import Predictor  # noqa: E402

PAGE = Path(__file__).with_name("live.html")
predictor: Predictor | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global predictor
    predictor = Predictor()      # modèles chargés une seule fois au démarrage
    yield


app = FastAPI(title="Prédiction des tendances et de l'engagement sur les réseaux sociaux : Facebook", lifespan=lifespan)


class Draft(BaseModel):
    text: str = Field("", max_length=10_000)
    typical: float = Field(..., gt=0, le=10_000_000)   # interactions habituelles par post de la page
    when: datetime | None = None


@app.get("/")
def page():
    return FileResponse(PAGE, media_type="text/html; charset=utf-8")


@app.get("/api/info")
def info():
    return predictor.info()


@app.post("/api/predict")
def predict(d: Draft):
    t0 = time.perf_counter()
    out = predictor.predict(d.text, d.typical, d.when)
    out["ms"] = round((time.perf_counter() - t0) * 1000)
    return out


class MapRequest(BaseModel):
    text: str = Field("", max_length=10_000)
    typical: float = Field(..., gt=0, le=10_000_000)
    start: datetime | None = None
    days: int = Field(7, ge=1, le=14)


@app.post("/api/timemap")
def timemap(r: MapRequest):
    """Interactions estimées pour chaque heure des prochains jours (carte horaire)."""
    t0 = time.perf_counter()
    out = predictor.time_map(r.text, r.typical, r.start or datetime.now(), r.days)
    out["ms"] = round((time.perf_counter() - t0) * 1000)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    port = ap.parse_args().port
    print(f"Interface : http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
