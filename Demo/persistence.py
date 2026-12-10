"""Run a synthetic REST-to-MCP persistence demo with an isolated SQLite file."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from queue import Empty, Queue
from tempfile import NamedTemporaryFile
from threading import Thread
from unittest.mock import patch

import httpx
import numpy as np

from memorymesh.api.main import app
from memorymesh.core.config import settings
from memorymesh.memory.embedder import Embedder

AGENT = "demo-agent"
SESSION = "demo-session"
PREFERENCE = "The user prefers concise bullet points."
DISTRACTOR = "The office kitchen closes at six."
QUERY = "How should I format my response?"


def demo_encode(self: Embedder, text: str | list[str]) -> np.ndarray:
    """A fixed pair of vectors for the demo's synthetic preference and distractor."""
    inputs = [text] if isinstance(text, str) else text
    vectors = np.array(
        [[1, 0] if item in {PREFERENCE, QUERY} else [0, 1] for item in inputs],
        dtype=np.float32,
    )
    return vectors[0] if isinstance(text, str) else vectors


def offline_model():
    def load(embedder: Embedder) -> None:
        embedder.model_name = "memorymesh-demo-offline"
        embedder.dimension = 2

    return patch.multiple(Embedder, load=load, encode=demo_encode)


async def save_and_restart(db: Path) -> str:
    with patch.object(settings, "db_path", str(db)):
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://memorymesh") as client,
        ):
            stored = await client.post(
                "/v1/memories/batch",
                json={
                    "memories": [
                        {
                            "agent_id": AGENT,
                            "session_id": session_id,
                            "memory_type": kind,
                            "content": content,
                        }
                        for content, kind, session_id in [
                            (DISTRACTOR, "semantic", SESSION),
                            (PREFERENCE, "preference", SESSION),
                            (PREFERENCE, "preference", "other-session"),
                        ]
                    ]
                },
            )
            stored.raise_for_status()
            memory_id = stored.json()[1]["id"]
            print(f"[REST] Saved {memory_id[:8]}: {PREFERENCE}", flush=True)

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://memorymesh") as client,
        ):
            reloaded = await client.get(f"/v1/memories/{memory_id}")
            reloaded.raise_for_status()
            if reloaded.json()["content"] != PREFERENCE:
                raise RuntimeError("REST returned different content after restart.")
            print("[SQLite] Restarted REST and verified the same memory ID.", flush=True)
    return memory_id


def recall_via_mcp(db: Path, expected_id: str, real_model: bool) -> None:
    command = [sys.executable, "-m", "memorymesh.mcp.server"]
    if not real_model:
        command = [
            sys.executable,
            "-c",
            "from Demo.persistence import offline_model; "
            "from memorymesh.mcp.server import run_mcp\n"
            "with offline_model():\n"
            "    run_mcp()",
        ]
    # Use blocking subprocess pipes for the demo so the same client works on Windows.
    with subprocess.Popen(
        command,
        env={**os.environ, "DB_PATH": str(db)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        lines: Queue[str | None] = Queue()

        def read_output() -> None:
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        reader = Thread(target=read_output, daemon=True)
        reader.start()

        def request(method: str, params: dict, request_id: int | None = None) -> dict:
            message = {"jsonrpc": "2.0", "method": method, "params": params}
            if request_id is not None:
                message["id"] = request_id
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            if request_id is None:
                return {}
            try:
                response_line = lines.get(timeout=180 if real_model else 300)
            except Empty as exc:
                raise RuntimeError(f"MCP timed out during {method}.") from exc
            if response_line is None:
                raise RuntimeError(f"MCP exited during {method}.")
            response = json.loads(response_line)
            if response.get("id") != request_id or "error" in response:
                raise RuntimeError(f"Unexpected MCP response during {method}.")
            return response["result"]

        try:
            request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "memorymesh-demo", "version": "1.0"},
                },
                1,
            )
            request("notifications/initialized", {})
            found = request(
                "tools/call",
                {
                    "name": "retrieve_memories",
                    "arguments": {
                        "agent_id": AGENT,
                        "session_id": SESSION,
                        "read_only": True,
                        "query": QUERY,
                        "k": 3,
                        "min_score": 0.0,
                    },
                },
                2,
            )
            if found.get("isError"):
                raise RuntimeError("The MCP retrieval tool returned an error.")
            results = json.loads(found["content"][0]["text"])
            if (
                len(results) != 2
                or results[0]["id"] != expected_id
                or results[0]["content"] != PREFERENCE
                or results[1]["content"] != DISTRACTOR
            ):
                raise RuntimeError("MCP did not rank the preference first within the session.")
            source = request(
                "tools/call",
                {"name": "get_memory_source", "arguments": {"memory_id": expected_id}},
                3,
            )
            if source.get("isError"):
                raise RuntimeError("MCP could not read the original memory.")
            memory = json.loads(source["content"][0]["text"])
            if memory["access_count"] != 0:
                raise RuntimeError("Read-only search changed the access count.")
            print(f"[MCP] Asked: {QUERY}", flush=True)
            print(f"[MCP] Recalled {results[0]['id'][:8]}: {results[0]['content']}", flush=True)
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            reader.join(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-model", action="store_true", help="Use the configured embedding model."
    )
    args = parser.parse_args()
    mode = "configured embedding model" if args.real_model else "offline smoke test"
    print(f"MemoryMesh persistence demo ({mode})", flush=True)
    with NamedTemporaryFile(prefix="memorymesh-demo-", suffix=".db", dir=".", delete=False) as temp:
        db = Path(temp.name).resolve()
    try:
        if args.real_model:
            memory_id = asyncio.run(save_and_restart(db))
        else:
            with offline_model():
                memory_id = asyncio.run(save_and_restart(db))
        recall_via_mcp(db, memory_id, args.real_model)
        print("PASS: One memory survived a restart and crossed transports.", flush=True)
    finally:
        for suffix in ("", "-shm", "-wal"):
            db.with_name(db.name + suffix).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
