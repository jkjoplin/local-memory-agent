import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from aiohttp import web

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer
except ImportError:  # pragma: no cover - optional runtime fallback
    FileSystemEventHandler = object
    Observer = None


LOGGER = logging.getLogger("memory-agent")
OLLAMA_URL = "http://localhost:11434/api/generate"
INGEST_MODEL = "qwen2.5:7b"
CONSOLIDATE_MODEL = "qwen3.5:9b"
VISION_MODEL = "gemma3:12b"
SUPPORTED_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".csv",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".html",
    ".css",
    ".yaml",
    ".yml",
}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def parse_json_response(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


async def ollama_generate(model: str, prompt: str, images: list[str] | None = None) -> str:
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False}
    if images:
        payload["images"] = images
    if model == CONSOLIDATE_MODEL:
        payload["options"] = {"num_predict": -1}

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(OLLAMA_URL, json=payload)
    except httpx.HTTPError as exc:
        LOGGER.error("Ollama request failed for model %s: %s", model, exc)
        LOGGER.error("Ensure Ollama is running, then pull the model with: ollama pull %s", model)
        raise RuntimeError(f"Ollama unavailable for model {model}") from exc

    if response.status_code >= 400:
        detail = response.text.strip()
        LOGGER.error("Ollama returned %s for model %s: %s", response.status_code, model, detail)
        LOGGER.error("If the model is missing, pull it with: ollama pull %s", model)
        raise RuntimeError(f"Ollama error for model {model}: {detail}")

    data = response.json()
    result = data.get("response")
    if not isinstance(result, str):
        raise RuntimeError(f"Unexpected Ollama response payload for model {model}")
    return result


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        with contextlib.suppress(UnicodeDecodeError):
            return path.read_text(encoding=encoding)
    return path.read_text(encoding="utf-8", errors="replace")


def encode_file_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def ensure_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


@dataclass
class ExtractedMemory:
    raw_text: str
    source: str


class MemoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._lock = asyncio.Lock()
        self._initialize()

    def _initialize(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT,
                    raw_text TEXT,
                    summary TEXT,
                    entities TEXT,
                    topics TEXT,
                    importance REAL,
                    consolidated INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS consolidations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    connections TEXT,
                    insights TEXT,
                    memory_ids TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    async def add_memory(
        self,
        source: str,
        raw_text: str,
        summary: str,
        entities: list[str],
        topics: list[str],
        importance: float,
    ) -> int:
        async with self._lock:
            cursor = self.connection.execute(
                """
                INSERT INTO memories (source, raw_text, summary, entities, topics, importance)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    source,
                    raw_text,
                    summary,
                    json.dumps(entities),
                    json.dumps(topics),
                    importance,
                ),
            )
            self.connection.commit()
            return int(cursor.lastrowid)

    async def add_consolidation(
        self,
        connections: list[str],
        insights: list[str],
        memory_ids: list[int],
    ) -> int:
        async with self._lock:
            cursor = self.connection.execute(
                """
                INSERT INTO consolidations (connections, insights, memory_ids)
                VALUES (?, ?, ?)
                """,
                (json.dumps(connections), json.dumps(insights), json.dumps(memory_ids)),
            )
            self.connection.commit()
            return int(cursor.lastrowid)

    async def list_memories(self) -> list[dict[str, Any]]:
        async with self._lock:
            rows = self.connection.execute(
                """
                SELECT id, source, raw_text, summary, entities, topics, importance, consolidated, created_at
                FROM memories
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()
        return [self._memory_row_to_dict(row) for row in rows]

    async def list_recent_unconsolidated_memories(self, limit: int = 25) -> list[dict[str, Any]]:
        async with self._lock:
            rows = self.connection.execute(
                """
                SELECT id, source, raw_text, summary, entities, topics, importance, consolidated, created_at
                FROM memories
                WHERE consolidated = 0
                ORDER BY importance DESC, created_at ASC, id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._memory_row_to_dict(row) for row in rows]

    async def list_consolidations(self, limit: int = 50) -> list[dict[str, Any]]:
        async with self._lock:
            rows = self.connection.execute(
                """
                SELECT id, connections, insights, memory_ids, created_at
                FROM consolidations
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._consolidation_row_to_dict(row) for row in rows]

    async def mark_memories_consolidated(self, memory_ids: list[int]) -> None:
        if not memory_ids:
            return
        placeholders = ",".join("?" for _ in memory_ids)
        async with self._lock:
            self.connection.execute(
                f"UPDATE memories SET consolidated = 1 WHERE id IN ({placeholders})",
                memory_ids,
            )
            self.connection.commit()

    async def delete_memory(self, memory_id: int) -> bool:
        async with self._lock:
            cursor = self.connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self.connection.commit()
            return cursor.rowcount > 0

    async def clear(self) -> None:
        async with self._lock:
            self.connection.execute("DELETE FROM memories")
            self.connection.execute("DELETE FROM consolidations")
            self.connection.commit()

    async def get_status(self) -> dict[str, Any]:
        async with self._lock:
            memory_count = self.connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            consolidation_count = self.connection.execute("SELECT COUNT(*) FROM consolidations").fetchone()[0]
            unconsolidated_count = self.connection.execute(
                "SELECT COUNT(*) FROM memories WHERE consolidated = 0"
            ).fetchone()[0]
        return {
            "memory_count": memory_count,
            "consolidation_count": consolidation_count,
            "unconsolidated_count": unconsolidated_count,
            "db_path": str(self.db_path),
        }

    def _memory_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "source": row["source"],
            "raw_text": row["raw_text"],
            "summary": row["summary"],
            "entities": json.loads(row["entities"] or "[]"),
            "topics": json.loads(row["topics"] or "[]"),
            "importance": row["importance"],
            "consolidated": row["consolidated"],
            "created_at": row["created_at"],
        }

    def _consolidation_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "connections": json.loads(row["connections"] or "[]"),
            "insights": json.loads(row["insights"] or "[]"),
            "memory_ids": json.loads(row["memory_ids"] or "[]"),
            "created_at": row["created_at"],
        }


class IngestAgent:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def ingest_text(self, text: str, source: str) -> dict[str, Any]:
        prompt = (
            "Extract structured memory metadata from the text below.\n"
            "Return strict JSON with this schema:\n"
            '{"summary": string, "entities": string[], "topics": string[], "importance": number}\n'
            "Importance must be a number between 0 and 1.\n\n"
            f"Text:\n{text}"
        )
        raw_response = await ollama_generate(INGEST_MODEL, prompt)
        parsed = parse_json_response(raw_response)
        summary = str(parsed.get("summary", "")).strip() or text[:240]
        entities = ensure_list(parsed.get("entities"))
        topics = ensure_list(parsed.get("topics"))
        importance_raw = parsed.get("importance", 0.5)
        with contextlib.suppress(TypeError, ValueError):
            importance = max(0.0, min(1.0, float(importance_raw)))
            memory_id = await self.store.add_memory(source, text, summary, entities, topics, importance)
            return {
                "id": memory_id,
                "source": source,
                "summary": summary,
                "entities": entities,
                "topics": topics,
                "importance": importance,
            }

        importance = 0.5
        memory_id = await self.store.add_memory(source, text, summary, entities, topics, importance)
        return {
            "id": memory_id,
            "source": source,
            "summary": summary,
            "entities": entities,
            "topics": topics,
            "importance": importance,
        }

    async def ingest_path(self, path: Path) -> dict[str, Any]:
        extracted = await self._extract_memory(path)
        return await self.ingest_text(extracted.raw_text, extracted.source)

    async def _extract_memory(self, path: Path) -> ExtractedMemory:
        suffix = path.suffix.lower()
        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            prompt = (
                "Describe this image as memory-ready text. Focus on concrete details, people, objects, "
                "locations, visible text, and likely context. Keep it concise but information-dense."
            )
            description = await ollama_generate(VISION_MODEL, prompt, images=[encode_file_base64(path)])
            return ExtractedMemory(raw_text=description.strip(), source=str(path))

        if suffix in SUPPORTED_AUDIO_EXTENSIONS:
            transcript = await self._transcribe_audio(path)
            return ExtractedMemory(raw_text=transcript, source=str(path))

        if suffix in SUPPORTED_VIDEO_EXTENSIONS:
            description = await self._describe_video(path)
            return ExtractedMemory(raw_text=description, source=str(path))

        text = read_text_file(path)
        return ExtractedMemory(raw_text=text, source=str(path))

    async def _transcribe_audio(self, path: Path) -> str:
        if shutil.which("whisper") is None:
            LOGGER.warning("whisper CLI is not installed; storing placeholder for %s", path)
            return f"Audio file {path.name} could not be transcribed because whisper CLI is not installed."

        def run_whisper() -> str:
            with tempfile.TemporaryDirectory(prefix="memory-agent-whisper-") as tmp_dir:
                command = [
                    "whisper",
                    str(path),
                    "--output_format",
                    "text",
                    "--output_dir",
                    tmp_dir,
                ]
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                if result.returncode != 0:
                    LOGGER.warning("whisper failed for %s: %s", path, result.stderr.strip())
                    return (
                        f"Audio file {path.name} could not be transcribed. whisper error: "
                        f"{result.stderr.strip() or result.stdout.strip() or 'unknown error'}"
                    )
                transcript_path = Path(tmp_dir) / f"{path.stem}.txt"
                if transcript_path.exists():
                    return transcript_path.read_text(encoding="utf-8", errors="replace")
                return f"Audio file {path.name} produced no transcript output."

        return await asyncio.to_thread(run_whisper)

    async def _describe_video(self, path: Path) -> str:
        if shutil.which("ffmpeg") is None:
            LOGGER.warning("ffmpeg is not installed; storing placeholder for %s", path)
            return f"Video file {path.name} could not be processed because ffmpeg is not installed."

        def extract_frames() -> list[Path]:
            temp_dir = Path(tempfile.mkdtemp(prefix="memory-agent-video-"))
            frame_pattern = temp_dir / "frame-%03d.jpg"
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-vf",
                "fps=1/10,scale=1280:-1",
                "-frames:v",
                "6",
                str(frame_pattern),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                shutil.rmtree(temp_dir, ignore_errors=True)
                raise RuntimeError(result.stderr.strip() or "ffmpeg failed")
            return sorted(temp_dir.glob("frame-*.jpg"))

        temp_dir: Path | None = None
        try:
            frames = await asyncio.to_thread(extract_frames)
            if not frames:
                return f"Video file {path.name} produced no frames for analysis."
            temp_dir = frames[0].parent
            prompt = (
                "These frames come from a single video. Summarize the video as memory-ready text. "
                "Note events, people, objects, setting, and any visible text."
            )
            images = [encode_file_base64(frame) for frame in frames]
            return (await ollama_generate(VISION_MODEL, prompt, images=images)).strip()
        except Exception as exc:  # pragma: no cover - runtime environment dependent
            LOGGER.warning("Video processing failed for %s: %s", path, exc)
            return f"Video file {path.name} could not be processed. Error: {exc}"
        finally:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)


class ConsolidateAgent:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def consolidate(self) -> dict[str, Any]:
        memories = await self.store.list_recent_unconsolidated_memories()
        if len(memories) < 2:
            return {
                "created": False,
                "reason": "Need at least two unconsolidated memories.",
                "memory_count": len(memories),
            }

        memory_text = "\n\n".join(
            f"Memory #{item['id']}\n"
            f"Source: {item['source']}\n"
            f"Summary: {item['summary']}\n"
            f"Entities: {', '.join(item['entities'])}\n"
            f"Topics: {', '.join(item['topics'])}\n"
            f"Importance: {item['importance']}\n"
            f"Raw: {item['raw_text'][:800]}"
            for item in memories
        )
        prompt = (
            "Find meaningful cross-memory connections and higher-order insights.\n"
            "Return strict JSON with this schema:\n"
            '{"connections": string[], "insights": string[]}\n'
            "Connections should reference memory ids when relevant.\n\n"
            f"{memory_text}"
        )
        raw_response = await ollama_generate(CONSOLIDATE_MODEL, prompt)
        parsed = parse_json_response(raw_response)
        connections = ensure_list(parsed.get("connections"))
        insights = ensure_list(parsed.get("insights"))
        if not connections and not insights:
            return {"created": False, "reason": "Model returned no usable connections or insights."}

        memory_ids = [int(item["id"]) for item in memories]
        consolidation_id = await self.store.add_consolidation(connections, insights, memory_ids)
        await self.store.mark_memories_consolidated(memory_ids)
        return {
            "created": True,
            "id": consolidation_id,
            "memory_ids": memory_ids,
            "connections": connections,
            "insights": insights,
        }


class QueryAgent:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def query(self, question: str) -> dict[str, Any]:
        memories = await self.store.list_memories()
        consolidations = await self.store.list_consolidations()
        if not memories and not consolidations:
            return {"answer": "No memories stored yet.", "sources": []}

        memory_context = "\n\n".join(
            f"Memory #{item['id']}\n"
            f"Source: {item['source']}\n"
            f"Summary: {item['summary']}\n"
            f"Entities: {', '.join(item['entities'])}\n"
            f"Topics: {', '.join(item['topics'])}\n"
            f"Raw: {item['raw_text'][:1200]}"
            for item in memories[:50]
        )
        consolidation_context = "\n\n".join(
            f"Consolidation #{item['id']}\n"
            f"Memory IDs: {item['memory_ids']}\n"
            f"Connections: {' | '.join(item['connections'])}\n"
            f"Insights: {' | '.join(item['insights'])}"
            for item in consolidations[:25]
        )
        prompt = (
            "Answer the question using only the provided memories and consolidations.\n"
            "Cite factual claims with [Memory #N] and optional [Consolidation #N].\n"
            "If the answer is uncertain, say so.\n\n"
            f"Question:\n{question}\n\n"
            f"Memories:\n{memory_context}\n\n"
            f"Consolidations:\n{consolidation_context}"
        )
        answer = await ollama_generate(INGEST_MODEL, prompt)
        citations = sorted(set(re.findall(r"\[(Memory|Consolidation) #(\d+)\]", answer)))
        formatted_sources = [f"{kind} #{identifier}" for kind, identifier in citations]
        return {"answer": answer.strip(), "sources": formatted_sources}


class InboxEventHandler(FileSystemEventHandler):
    def __init__(self, loop: asyncio.AbstractEventLoop, callback) -> None:
        super().__init__()
        self.loop = loop
        self.callback = callback

    def on_created(self, event) -> None:  # pragma: no cover - watchdog runtime integration
        if getattr(event, "is_directory", False):
            return
        self.loop.call_soon_threadsafe(asyncio.create_task, self.callback(Path(event.src_path)))


class AlwaysOnMemoryAgent:
    def __init__(self, watch_dir: Path, db_path: Path, consolidate_every_minutes: int) -> None:
        self.watch_dir = watch_dir
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.store = MemoryStore(db_path)
        self.ingest_agent = IngestAgent(self.store)
        self.consolidate_agent = ConsolidateAgent(self.store)
        self.query_agent = QueryAgent(self.store)
        self.consolidate_every_minutes = consolidate_every_minutes
        self._observer: Observer | None = None
        self._polling_task: asyncio.Task | None = None
        self._consolidation_task: asyncio.Task | None = None
        self._seen_files: set[str] = set()

    async def start(self) -> None:
        self._seed_seen_files()
        self._start_watcher()
        self._consolidation_task = asyncio.create_task(self._consolidation_loop())

    async def stop(self) -> None:
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=5)
        if self._polling_task:
            self._polling_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._polling_task
        if self._consolidation_task:
            self._consolidation_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._consolidation_task

    def _seed_seen_files(self) -> None:
        for path in self.watch_dir.iterdir():
            if path.is_file():
                self._seen_files.add(str(path.resolve()))

    def _start_watcher(self) -> None:
        loop = asyncio.get_running_loop()
        if Observer is not None:
            handler = InboxEventHandler(loop, self.process_inbox_file)
            observer = Observer()
            observer.schedule(handler, str(self.watch_dir), recursive=False)
            observer.daemon = True
            observer.start()
            self._observer = observer
            LOGGER.info("Watching inbox with watchdog: %s", self.watch_dir)
            return

        LOGGER.warning("watchdog is unavailable; falling back to polling for %s", self.watch_dir)
        self._polling_task = asyncio.create_task(self._poll_inbox_loop())

    async def _poll_inbox_loop(self) -> None:
        while True:
            for path in self.watch_dir.iterdir():
                resolved = str(path.resolve())
                if path.is_file() and resolved not in self._seen_files:
                    self._seen_files.add(resolved)
                    asyncio.create_task(self.process_inbox_file(path))
            await asyncio.sleep(5)

    async def _consolidation_loop(self) -> None:
        while True:
            await asyncio.sleep(max(1, self.consolidate_every_minutes) * 60)
            try:
                result = await self.consolidate_agent.consolidate()
                LOGGER.info("Scheduled consolidation result: %s", result)
            except Exception as exc:  # pragma: no cover - runtime robustness
                LOGGER.exception("Scheduled consolidation failed: %s", exc)

    async def process_inbox_file(self, path: Path) -> dict[str, Any] | None:
        resolved = str(path.resolve())
        self._seen_files.add(resolved)
        await asyncio.sleep(1)
        if not path.exists():
            return None
        try:
            result = await self.ingest_agent.ingest_path(path)
            LOGGER.info("Ingested %s as memory %s", path, result["id"])
            return result
        except Exception as exc:
            LOGGER.exception("Failed to ingest file %s: %s", path, exc)
            return {"error": str(exc), "source": str(path)}

    async def status(self) -> dict[str, Any]:
        status = await self.store.get_status()
        status.update(
            {
                "watch_dir": str(self.watch_dir),
                "consolidate_every_minutes": self.consolidate_every_minutes,
                "watcher": "watchdog" if self._observer else "polling",
            }
        )
        return status


def create_app(agent: AlwaysOnMemoryAgent) -> web.Application:
    app = web.Application()
    app["agent"] = agent

    async def on_startup(_: web.Application) -> None:
        await agent.start()

    async def on_cleanup(_: web.Application) -> None:
        await agent.stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    async def status_handler(_: web.Request) -> web.Response:
        return web.json_response(await agent.status())

    async def memories_handler(_: web.Request) -> web.Response:
        memories = await agent.store.list_memories()
        consolidations = await agent.store.list_consolidations()
        return web.json_response({"memories": memories, "consolidations": consolidations})

    async def ingest_handler(request: web.Request) -> web.Response:
        payload = await request.json()
        text = str(payload.get("text", "")).strip()
        source = str(payload.get("source", "api"))
        if not text:
            return web.json_response({"error": "text is required"}, status=400)
        try:
            result = await agent.ingest_agent.ingest_text(text, source)
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def query_handler(request: web.Request) -> web.Response:
        question = str(request.query.get("q", "")).strip()
        if not question:
            return web.json_response({"error": "q is required"}, status=400)
        try:
            result = await agent.query_agent.query(question)
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def consolidate_handler(_: web.Request) -> web.Response:
        try:
            return web.json_response(await agent.consolidate_agent.consolidate())
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def delete_handler(request: web.Request) -> web.Response:
        payload = await request.json()
        memory_id = payload.get("memory_id")
        if not isinstance(memory_id, int):
            return web.json_response({"error": "memory_id must be an integer"}, status=400)
        deleted = await agent.store.delete_memory(memory_id)
        return web.json_response({"deleted": deleted, "memory_id": memory_id})

    async def clear_handler(_: web.Request) -> web.Response:
        await agent.store.clear()
        return web.json_response({"cleared": True})

    app.router.add_get("/status", status_handler)
    app.router.add_get("/memories", memories_handler)
    app.router.add_post("/ingest", ingest_handler)
    app.router.add_get("/query", query_handler)
    app.router.add_post("/consolidate", consolidate_handler)
    app.router.add_post("/delete", delete_handler)
    app.router.add_post("/clear", clear_handler)
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-first always-on memory agent")
    parser.add_argument("--watch", default="./inbox", help="Directory to watch for new files")
    parser.add_argument("--port", type=int, default=8888, help="HTTP port")
    parser.add_argument(
        "--consolidate-every",
        type=int,
        default=30,
        help="Run consolidation every N minutes",
    )
    parser.add_argument("--db", default="./memory.db", help="SQLite database path")
    return parser.parse_args()


async def main() -> None:
    configure_logging()
    args = parse_args()
    agent = AlwaysOnMemoryAgent(
        watch_dir=Path(args.watch).expanduser(),
        db_path=Path(args.db).expanduser(),
        consolidate_every_minutes=args.consolidate_every,
    )
    app = create_app(agent)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", args.port)
    LOGGER.info("Starting API server on port %s", args.port)
    await site.start()
    stop_event = asyncio.Event()
    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
