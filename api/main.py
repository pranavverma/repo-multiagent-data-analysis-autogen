import logging
from contextlib import asynccontextmanager

import httpx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import AnalysisRequest, AnalysisResponse, HealthResponse
from src.agents.orchestrator import AnalysisOrchestrator
from src.utils.helpers import ensure_dirs, setup_logging

setup_logging()
logger = logging.getLogger(__name__)

cfg: dict = {}


def _load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cfg
    cfg = _load_config()
    ensure_dirs(cfg)
    yield


app = FastAPI(
    title="Multi-Agent Data Analysis API",
    description=(
        "Orchestrates a DataAnalyst → Critic → CodeExecutor AutoGen group chat "
        "to perform exploratory data analysis on any tabular dataset. "
        "Charts are saved to disk; findings are returned as structured JSON."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Check whether the API is up and Ollama is reachable."""
    reachable = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{cfg['ollama']['base_url'].rstrip('/v1')}/api/tags")
            reachable = r.status_code == 200
    except Exception:
        pass
    return HealthResponse(
        status="ok",
        ollama_reachable=reachable,
        model=cfg.get("ollama", {}).get("model", "unknown"),
    )


@app.post("/analyze", response_model=AnalysisResponse)
def run_analysis(req: AnalysisRequest):
    """
    Kick off the multi-agent analysis pipeline.

    The call is synchronous and may take several minutes depending on dataset
    size and the number of analysis goals.  For long-running jobs consider
    wrapping this in a background task queue.
    """
    run_cfg = cfg.copy()
    if req.max_rounds is not None:
        run_cfg = {**cfg, "analysis": {**cfg["analysis"], "max_rounds": req.max_rounds}}

    try:
        orchestrator = AnalysisOrchestrator(run_cfg)
        result = orchestrator.run(req.dataset_path, req.goals)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return AnalysisResponse(**result)
