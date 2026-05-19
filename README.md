# Multi-Agent Data Analysis — AutoGen

Give this system a tabular dataset and a list of analysis goals in plain
language.  Three specialised agents collaborate to produce a complete
exploratory data analysis: descriptive statistics, correlation matrices,
distribution plots, categorical breakdowns, and a written findings summary —
all without you writing a single line of analysis code.

---

## How it works

```
User request (dataset + goals)
         │
         ▼
┌─────────────────┐
│  CodeExecutor   │  Initiates the conversation; executes every Python
│  (UserProxy)    │  code block produced by the DataAnalyst
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  DataAnalyst    │  Plans the EDA, writes pandas/seaborn code, saves charts
│  (Assistant)    │  to disk, prints a "Key Findings" summary
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Critic      │  Reviews completeness and statistical correctness.
│  (Assistant)    │  Gives one round of targeted feedback if needed,
└────────┬────────┘  then signals approval.
         │
    TERMINATE
```

The DataAnalyst ↔ Critic loop runs up to `max_rounds` times.  Once the Critic
approves, the DataAnalyst emits `TERMINATE` and the GroupChatManager stops.

---

## Technical stack

| Layer | Technology |
|-------|-----------|
| Multi-agent framework | [AutoGen](https://github.com/microsoft/autogen) 0.2 |
| LLM backend | Ollama (local) — any OpenAI-compatible endpoint works |
| Data processing | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| API server | FastAPI + Uvicorn |
| Config | YAML + python-dotenv |
| Testing | pytest |

---

## Prerequisites

**Ollama** must be running with a model pulled:

```bash
# Install from https://ollama.com
ollama pull llama3.2
```

**Python 3.11+** with a virtual environment:

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Environment variables** (optional overrides):

```bash
cp .env.example .env
# Edit .env if you want to point at a different model or work directory
```

---

## Quick start

### CLI

```bash
# Analyse the included sample retail dataset
python scripts/analyze.py data/sample.csv \
  "Summarise revenue trends across months" \
  "Compare performance across regions" \
  "Show the correlation between discount rate and profit margin"
```

Expected output:

```
============================================================
  Multi-Agent Data Analysis
============================================================
  Dataset : data/sample.csv
  Goals   : 3
    1. Summarise revenue trends across months
    2. Compare performance across regions
    3. Show the correlation between discount rate and profit margin
============================================================

[DataAnalyst] Writing EDA code...
[CodeExecutor] Running...
[Critic] Analysis approved...

============================================================
  Analysis Complete
============================================================

Dataset shape : 30 rows × 7 columns
Agent turns   : 6
Charts saved  : 5
  → outputs/dist_revenue.png
  → outputs/dist_units_sold.png
  → outputs/correlation_heatmap.png
  → outputs/bar_region.png
  → outputs/bar_product_category.png

--- Key Findings ---

• Revenue peaked in March driven by Electronics in the North region.
• Books carry the highest profit margin (avg 47%) despite lower unit prices.
• Discount rate shows a mild negative correlation with profit margin (r = -0.41).
• The South region leads in Electronics revenue; the West dominates Books volume.
```

### API server

```bash
uvicorn api.main:app --reload
# Docs at http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "data/sample.csv",
    "goals": [
      "Identify top-performing product categories",
      "Analyse revenue trends by month"
    ]
  }'
```

---

## API reference

### `GET /health`

Returns Ollama reachability and the configured model name.

```json
{
  "status": "ok",
  "ollama_reachable": true,
  "model": "llama3.2"
}
```

### `POST /analyze`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `dataset_path` | string | ✓ | Path to dataset file (CSV, XLSX, JSON, Parquet) |
| `goals` | string[] | ✓ | Analysis goals in plain language |
| `max_rounds` | integer | — | Override config `max_rounds` (5–40) |

**Response:**

```json
{
  "dataset": "data/sample.csv",
  "shape": { "rows": 30, "columns": 7 },
  "goals": ["..."],
  "findings": "• Revenue peaked in March...",
  "charts": ["outputs/dist_revenue.png", "..."],
  "turns": 6
}
```

---

## Configuration — `config/config.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `ollama.base_url` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `ollama.model` | `llama3.2` | Any model available via `ollama list` |
| `ollama.temperature` | `0.2` | Lower = more deterministic code generation |
| `analysis.work_dir` | `work_dir` | Where AutoGen writes and runs generated .py files |
| `analysis.output_dir` | `outputs` | Destination directory for chart PNG files |
| `analysis.use_docker` | `false` | Sandbox code execution in Docker (recommended for production) |
| `analysis.max_rounds` | `20` | Hard cap on GroupChat turns |

### Using OpenAI instead of Ollama

Update `config/config.yaml`:

```yaml
ollama:
  base_url: "https://api.openai.com/v1"
  api_key: "sk-..."
  model: "gpt-4o"
  temperature: 0.2
```

Or set the environment variable overrides in `.env`.

---

## Supported dataset formats

| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| TSV | `.tsv` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |
| Parquet | `.parquet` |

---

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

The agent construction tests verify naming, system messages, and config
wiring without making any LLM calls.  The tool tests exercise data loading
and null detection on temporary files.

---

## Project layout

```
├── api/
│   ├── main.py        FastAPI app — /health, /analyze
│   └── schemas.py     Pydantic request/response models
├── config/
│   └── config.yaml
├── data/
│   └── sample.csv     30-row retail dataset for quick testing
├── scripts/
│   └── analyze.py     CLI runner with progress output
├── src/
│   ├── agents/
│   │   ├── analyst.py      DataAnalyst — writes EDA code
│   │   ├── critic.py       Critic — reviews and approves analysis
│   │   ├── executor.py     CodeExecutor — runs generated Python
│   │   └── orchestrator.py Wires agents into GroupChat, drives run()
│   ├── tools/
│   │   ├── loader.py       Dataset loading + metadata extraction
│   │   └── visualizer.py   Chart helpers (imported by generated code)
│   └── utils/
│       └── helpers.py      Config loading, logging setup, dir creation
└── tests/
    ├── test_agents.py   Agent construction + config wiring (offline)
    └── test_tools.py    Data loader + null detection tests (offline)
```

---

## Extending this

- **Additional agents** — add a `StatisticsAgent` for hypothesis testing
  (t-tests, ANOVA) or a `ReportWriterAgent` that exports findings to PDF.
- **Async execution** — wrap `orchestrator.run()` in a Celery task and
  return a job ID immediately; poll `/jobs/{id}` for status.
- **Database sources** — extend `loader.py` to accept a SQLAlchemy
  connection string and run `pd.read_sql()` instead of reading files.
- **Docker sandbox** — set `use_docker: true` in config.yaml for production
  deployments where you don't trust the generated code to run on the host.
