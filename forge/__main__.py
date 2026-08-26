"""Start Forge: serve the UI on localhost and open a browser."""
from __future__ import annotations

import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from forge.server.app import create_app

PORT = 8757


def free_port(preferred: int) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("No free port for Forge.")


def main() -> int:
    port = free_port(PORT)
    url = f"http://127.0.0.1:{port}"
    if "--no-browser" not in sys.argv:
        threading.Thread(
            target=lambda: (time.sleep(1.2), webbrowser.open(url)), daemon=True).start()
    print(f"\n  Forge  ->  {url}\n  Ctrl+C to stop.\n")
    uvicorn.run(create_app(), host="127.0.0.1", port=port,
                log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
