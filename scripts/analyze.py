#!/usr/bin/env python3
"""
CLI entry point for the multi-agent data analysis pipeline.

Usage
-----
    python scripts/analyze.py <dataset_path> <goal1> [<goal2> ...]

Examples
--------
    python scripts/analyze.py data/sample.csv \
        "Summarise sales trends over time" \
        "Identify the top 5 product categories by revenue" \
        "Show the correlation between discount rate and profit margin"
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure the project root is on the path when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.orchestrator import AnalysisOrchestrator
from src.utils.helpers import ensure_dirs, load_config, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-agent EDA on a tabular dataset."
    )
    parser.add_argument("dataset", help="Path to the dataset file (CSV, XLSX, JSON, Parquet)")
    parser.add_argument("goals", nargs="+", help="One or more analysis goals in plain language")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config.yaml (default: config/config.yaml)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        help="Override max_rounds from config",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    if args.max_rounds:
        cfg["analysis"]["max_rounds"] = args.max_rounds

    ensure_dirs(cfg)

    print("\n" + "=" * 60)
    print("  Multi-Agent Data Analysis")
    print("=" * 60)
    print(f"  Dataset : {args.dataset}")
    print(f"  Goals   : {len(args.goals)}")
    for i, g in enumerate(args.goals, 1):
        print(f"    {i}. {g}")
    print("=" * 60 + "\n")

    orchestrator = AnalysisOrchestrator(cfg)
    result = orchestrator.run(args.dataset, args.goals)

    print("\n" + "=" * 60)
    print("  Analysis Complete")
    print("=" * 60)
    print(f"\nDataset shape : {result['shape']['rows']:,} rows × {result['shape']['columns']} columns")
    print(f"Agent turns   : {result['turns']}")
    print(f"Charts saved  : {len(result['charts'])}")
    for c in result["charts"]:
        print(f"  → {c}")
    print("\n--- Key Findings ---\n")
    print(result["findings"])
    print()


if __name__ == "__main__":
    main()
