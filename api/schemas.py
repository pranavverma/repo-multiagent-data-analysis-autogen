from pydantic import BaseModel, Field


class AnalysisRequest(BaseModel):
    dataset_path: str = Field(
        ...,
        description="Absolute or relative path to the dataset file (CSV, XLSX, JSON, Parquet).",
        examples=["data/sample.csv"],
    )
    goals: list[str] = Field(
        ...,
        min_length=1,
        description="One or more analysis goals expressed in plain language.",
        examples=[["Compare sales across regions", "Identify top-performing product categories"]],
    )
    max_rounds: int | None = Field(
        default=None,
        ge=5,
        le=40,
        description="Override the config max_rounds for this request.",
    )


class AnalysisResponse(BaseModel):
    dataset: str
    shape: dict
    goals: list[str]
    findings: str
    charts: list[str]
    turns: int


class HealthResponse(BaseModel):
    status: str
    ollama_reachable: bool
    model: str
