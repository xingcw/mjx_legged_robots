"""FastAPI server for the Go2 training visualization dashboard.

Run with:
    uv run --extra dashboard python -m dashboard.server [--port PORT] [--videos-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from dashboard.watcher import scan_runs, watch_sse

STATIC_DIR = Path(__file__).parent / "static"


def create_app(videos_dir: str) -> FastAPI:
    app = FastAPI(title="Go2 Training Dashboard")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC_DIR / "index.html").read_text()

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @app.get("/api/runs")
    async def list_runs():
        """Return all runs with metadata and step counts."""
        runs = scan_runs(videos_dir)
        result = []
        for name, info in sorted(runs.items(), reverse=True):
            meta = info["meta"] or {}
            steps_sorted = sorted(info["steps"].keys())
            result.append({
                "name": name,
                "created": meta.get("created", ""),
                "num_steps": len(steps_sorted),
                "steps": steps_sorted,
                "latest_step": steps_sorted[-1] if steps_sorted else None,
            })
        return result

    @app.get("/api/runs/{run_name}/steps/{step:int}/episodes")
    async def list_episodes(run_name: str, step: int):
        """Return list of HTML filenames for a given run and step."""
        runs = scan_runs(videos_dir)
        run = runs.get(run_name)
        if not run or step not in run["steps"]:
            raise HTTPException(404, "Run or step not found")
        return run["steps"][step]

    @app.get("/api/files/{file_path:path}")
    async def serve_file(file_path: str):
        """Serve a brax HTML file from the videos directory.

        Paths are relative to videos_dir, e.g.:
          /api/files/go2-ppo-20260411-041700/step_0/forward_slow_ep0.html
          /api/files/step_0/forward_slow_ep0.html  (legacy flat layout)
        """
        full_path = Path(videos_dir) / file_path
        # Prevent directory traversal
        try:
            full_path.resolve().relative_to(Path(videos_dir).resolve())
        except ValueError:
            raise HTTPException(403, "Access denied")
        if not full_path.is_file():
            raise HTTPException(404, "File not found")
        return FileResponse(
            str(full_path),
            media_type="text/html",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/events")
    async def sse_events():
        """SSE stream of new-file events."""
        return StreamingResponse(
            watch_sse(videos_dir),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Go2 Training Dashboard")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument(
        "--videos-dir", type=str, default="videos",
        help="Root directory containing training video outputs",
    )
    args = parser.parse_args()

    import uvicorn

    app = create_app(args.videos_dir)
    print(f"Dashboard starting at http://{args.host}:{args.port}")
    print(f"Videos directory: {Path(args.videos_dir).resolve()}")
    print(f"SSH tunnel: ssh -L {args.port}:localhost:{args.port} <tpu-vm>")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
