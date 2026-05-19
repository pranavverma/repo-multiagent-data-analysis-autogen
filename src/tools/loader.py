import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# File extensions we can handle without extra dependencies
_LOADERS = {
    ".csv": pd.read_csv,
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".json": pd.read_json,
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".parquet": pd.read_parquet,
}


def load_dataset(path: str) -> pd.DataFrame:
    """
    Load a tabular dataset from disk.  Format is inferred from the file
    extension; raises ValueError for unsupported types.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    ext = p.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(_LOADERS)}"
        )

    df = loader(path)
    logger.info(f"Loaded {path}: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Return a lightweight metadata snapshot that the DataAnalyst agent uses
    as its first context message — avoids sending the full dataframe over the
    LLM context window.
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    null_counts = df.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()

    return {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "columns": {
            "numeric": numeric_cols,
            "categorical": categorical_cols,
            "datetime": datetime_cols,
        },
        "null_counts": cols_with_nulls,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "sample": df.head(3).to_dict(orient="records"),
        "describe": df.describe(include="all").fillna("").to_dict(),
    }
