"""Script entry point for IDEs that launch a file rather than a module.

Visual Studio's Python projects debug a *startup file*; they have no notion of
`python -m uvicorn ...`. So this exists to give them one. It is exactly
equivalent to:

    python -m uvicorn router.service.app:app --reload --host 127.0.0.1 --port 8090

Environment knobs, so the same file serves the debug and hot-reload cases
without editing it:

    PORT=8090        which port to bind
    RELOAD=1         1 = reload on save (default), 0 = single process
    PROVIDER_MODE    mock (default) or live

Set RELOAD=0 when you need breakpoints to bind: with the reloader on, uvicorn
runs the app in a child process and the debugger is attached to the parent.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

_PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    # The reloader re-imports the app in a fresh subprocess, which only
    # inherits sys.path via PYTHONPATH -- so set it rather than relying on
    # whatever working directory the IDE happened to choose.
    root = str(_PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    existing = os.environ.get("PYTHONPATH", "")
    if root not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            f"{root}{os.pathsep}{existing}" if existing else root
        )

    os.environ.setdefault("PROVIDER_MODE", "mock")

    port = int(os.environ.get("PORT", "8090"))
    reload_enabled = os.environ.get("RELOAD", "1") not in ("0", "false", "False")

    print(f"provider mode: {os.environ['PROVIDER_MODE']}  reload: {reload_enabled}")
    print(f"dashboard:     http://127.0.0.1:{port}/")
    uvicorn.run(
        "router.service.app:app",
        host="127.0.0.1",
        port=port,
        reload=reload_enabled,
        reload_dirs=[root] if reload_enabled else None,
    )


if __name__ == "__main__":
    main()
