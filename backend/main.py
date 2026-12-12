"""
FastAPI Backend for the Healthcare Insurance Fraud Detection Platform.

Serves:
- REST API endpoints under /api/* for dashboard KPIs, provider exploration,
  TreeSHAP explanations, What-If simulation, batch CSV scoring, and RAG audit briefs.
- Zero-Node React + Tailwind CSS frontend from frontend/ at /.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.ml_service import FraudModelService
from backend.rag_service import RagInvestigationService

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def _load_dotenv() -> None:
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


_load_dotenv()

app = FastAPI(
    title="Healthcare Insurance Fraud Detection API",
    description="XGBoost + TreeSHAP + RAG Fraud Investigation Backend",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_frontend_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

ml_service = FraudModelService()
rag_service = RagInvestigationService()


class ManualPredictRequest(BaseModel):
    TotalClaims: float = Field(100, ge=1)
    UniqueBene: float = Field(50, ge=1)
    UniquePhysicians: float = Field(10, ge=1)
    AvgReimbursed: float = Field(800.0, ge=0.0)
    MaxReimbursed: float = Field(5000.0, ge=0.0)
    AvgClaimDays: float = Field(2.0, ge=0.0)
    InpatientRatio: float = Field(0.1, ge=0.0, le=1.0)
    AvgDiagCodes: float = Field(3.0, ge=0.0)
    DeceasedRatio: float = Field(0.0, ge=0.0, le=1.0)


class InvestigateRequest(BaseModel):
    provider_id: str | None = None
    manual_inputs: dict[str, float] | None = None
    question: str | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "providers_loaded": len(ml_service.df),
        "threshold": round(ml_service.threshold, 4),
        "rag_policies_indexed": len(rag_service.chunks),
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    return ml_service.get_overview()


@app.get("/api/providers")
def list_providers(
    search: str = Query("", description="Filter by Provider ID"),
    filter_mode: str = Query("all", description="all | high_risk | low_risk | actual_fraud"),
    sort_by: str = Query("risk_score"),
    sort_dir: str = Query("desc"),
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=1, le=100),
) -> dict[str, Any]:
    return ml_service.list_providers(
        search=search,
        filter_mode=filter_mode,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
    )


@app.get("/api/providers/{provider_id}")
def inspect_provider(provider_id: str) -> dict[str, Any]:
    res = ml_service.inspect_provider(provider_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Provider '{provider_id}' not found.")
    return res


@app.post("/api/predict")
def predict_manual(req: ManualPredictRequest) -> dict[str, Any]:
    return ml_service.predict_manual(req.model_dump())


@app.post("/api/investigate")
async def investigate(req: InvestigateRequest) -> dict[str, Any]:
    if req.provider_id:
        provider_data = ml_service.inspect_provider(req.provider_id)
        if provider_data is None:
            raise HTTPException(status_code=404, detail="Provider not found.")
    elif req.manual_inputs is not None:
        provider_data = ml_service.predict_manual(req.manual_inputs)
    else:
        raise HTTPException(
            status_code=400, detail="Provide either 'provider_id' or 'manual_inputs'."
        )

    return await rag_service.investigate(provider_data, question=req.question)


@app.post("/api/upload-predict")
async def upload_predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df_upload = pd.read_csv(io.BytesIO(content))
        return ml_service.predict_batch_csv(df_upload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not parse CSV file: {exc}"
        ) from exc


@app.get("/api/sample-csv")
def download_sample_csv() -> Response:
    csv_bytes = ml_service.get_sample_csv_bytes()
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=sample_providers_upload.csv"
        },
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_frontend() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))
