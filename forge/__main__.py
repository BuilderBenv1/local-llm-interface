"""Start Forge.

With no arguments this serves the UI on localhost and opens a browser. With a
subcommand it runs the CLI instead, so `python -m forge run build-tool` does
what `python -m forge.cli run build-tool` does.

Before this, extra arguments were accepted and silently discarded, so
`python -m forge run ...` printed a server banner and sat there. A typo'd
subcommand now reaches argparse and gets named, instead of opening a browser
on a UI nobody asked for.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from forge.server.app import create_app

PORT = 8757

# The only arguments that mean "serve". Everything else is a subcommand.
SERVE_ONLY = {"--no-browser", "--port"}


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


def preferred_port(argv: list[str]) -> int:
    if "--port" in argv:
        i = argv.index("--port")
        try:
            return int(argv[i + 1])
        except (IndexError, ValueError):
            raise SystemExit("--port needs a number.")
    return PORT


def main() -> int:
    argv = sys.argv[1:]
    first = argv[0] if argv else ""

    if first and first not in SERVE_ONLY:
        from forge.cli import main as cli_main
        return cli_main(argv)

    port = free_port(preferred_port(argv))
    url = f"http://127.0.0.1:{port}"
    if "--no-browser" not in argv:
        threading.Thread(
            target=lambda: (time.sleep(1.2), webbrowser.open(url)),
            daemon=True).start()
    print(f"\n  Forge  ->  {url}\n  Ctrl+C to stop.\n")
    uvicorn.run(create_app(), host="127.0.0.1", port=port,
                log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())