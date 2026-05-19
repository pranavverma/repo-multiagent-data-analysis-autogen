"""
Tests for data loading and visualizer utilities.
These tests run fully offline — no LLM calls involved.
"""

import os
import tempfile

import pandas as pd
import pytest

from src.tools.loader import get_dataset_summary, load_dataset


# ------------------------------------------------------------------ #
#  Fixtures                                                            #
# ------------------------------------------------------------------ #

@pytest.fixture
def sample_csv(tmp_path):
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=10, freq="W"),
        "region": ["North", "South"] * 5,
        "revenue": [1000, 1500, 1200, 1800, 900, 2000, 1100, 1700, 1300, 1600],
        "units": [10, 15, 12, 18, 9, 20, 11, 17, 13, 16],
    })
    fpath = tmp_path / "test.csv"
    df.to_csv(fpath, index=False)
    return str(fpath)


# ------------------------------------------------------------------ #
#  Loader tests                                                        #
# ------------------------------------------------------------------ #

class TestLoadDataset:
    def test_loads_csv(self, sample_csv):
        df = load_dataset(sample_csv)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (10, 4)

    def test_raises_for_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/path/data.csv")

    def test_raises_for_unsupported_extension(self, tmp_path):
        f = tmp_path / "data.xyz"
        f.write_text("dummy")
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_dataset(str(f))


class TestGetDatasetSummary:
    def test_summary_keys(self, sample_csv):
        df = load_dataset(sample_csv)
        summary = get_dataset_summary(df)
        for key in ("shape", "columns", "null_counts", "dtypes", "sample", "describe"):
            assert key in summary

    def test_shape_values(self, sample_csv):
        df = load_dataset(sample_csv)
        summary = get_dataset_summary(df)
        assert summary["shape"]["rows"] == 10
        assert summary["shape"]["columns"] == 4

    def test_no_nulls_on_clean_data(self, sample_csv):
        df = load_dataset(sample_csv)
        summary = get_dataset_summary(df)
        assert summary["null_counts"] == {}

    def test_null_detection(self, tmp_path):
        df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", None]})
        fpath = tmp_path / "nulls.csv"
        df.to_csv(fpath, index=False)
        summary = get_dataset_summary(load_dataset(str(fpath)))
        assert "a" in summary["null_counts"] or "b" in summary["null_counts"]
