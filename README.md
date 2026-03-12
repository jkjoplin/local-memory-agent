# local-memory-agent

Local-first always-on memory agent modeled after the Google reference architecture, but with all Google/Gemini dependencies removed and replaced by local Ollama models and local CLI tools.

## Features

- Three specialist agents over SQLite:
  - `IngestAgent` extracts `summary`, `entities`, `topics`, and `importance`
  - `ConsolidateAgent` finds connections across memories and stores insights
  - `QueryAgent` answers questions with `[Memory #N]` and `[Consolidation #N]` citations
- Watches `./inbox/` for new files and ingests text, images, audio, and video
- Local-only model routing through Ollama on `http://localhost:11434`
- HTTP API on port `8888`
- Streamlit dashboard for querying, ingesting, browsing, and manual consolidation

## Model routing

| Task | Model / Tool |
|------|---------------|
| Text ingest | `qwen2.5:7b` |
| Query answering | `qwen2.5:7b` |
| Consolidation | `qwen3.5:9b` |
| Image understanding | `gemma3:12b` |
| Video | `ffmpeg` frame extraction + `gemma3:12b` |
| Audio transcription | `whisper <file> --output_format text` |

The consolidation route sets Ollama `options.num_predict = -1` to reduce cutoff risk on longer reasoning outputs.

## Files

- `agent.py`: always-on agent, HTTP API, file watcher, timer loop, SQLite management
- `dashboard.py`: Streamlit UI against the local API
- `memory.db`: auto-created SQLite database
- `inbox/`: watched directory for file-based ingestion

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Install and run Ollama.
4. Pull the required local models:

```bash
ollama pull qwen2.5:7b
ollama pull qwen3.5:9b
ollama pull gemma3:12b
```

5. Optional local tools for media:

```bash
brew install ffmpeg
pip install openai-whisper
```

If `ffmpeg` or `whisper` are missing, the agent logs a warning and stores a placeholder memory instead of crashing.

## Run

Start the API server and watcher:

```bash
python agent.py --watch ./inbox --port 8888 --consolidate-every 30
```

Start the dashboard in another terminal:

```bash
streamlit run dashboard.py
```

## HTTP API

- `GET /status`
- `GET /memories`
- `POST /ingest` with `{"text": "...", "source": "..."}`
- `GET /query?q=...`
- `POST /consolidate`
- `POST /delete` with `{"memory_id": N}`
- `POST /clear`

## SQLite schema

The database is auto-created as `./memory.db` with:

```sql
CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT, raw_text TEXT, summary TEXT,
    entities TEXT, topics TEXT, importance REAL,
    consolidated INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE consolidations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    connections TEXT, insights TEXT, memory_ids TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## Notes

- No API keys are required.
- No Google, Gemini, or ADK dependencies are used.
- If Ollama is offline or a model is missing, the agent logs the failure and suggests the exact `ollama pull` command to run.
