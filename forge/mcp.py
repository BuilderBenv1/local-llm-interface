"""MCP servers as Forge tools.

Model Context Protocol over stdio: one child process per server, newline
delimited JSON-RPC on its stdin and stdout. That is the transport the protocol
actually specifies, and it is what lets a connector be `npx some-server`
instead of an HTTP endpoint somebody has to host.

Tools are namespaced `server.tool` so two servers can both expose `list_issues`
without colliding, and a node still only gets the tools its workflow names.

Secrets live in `{{secret:NAME}}` and are substituted at call time, never at
config time - so a token can be rotated without touching the config, and a
secret never sits in the prompt or in a run log. Resolution order is the OS
keychain, then the environment as `FORGE_SECRET_NAME`, then
`~/.forge/secrets.json`. Only the first two are real; the file is the fallback
for machines without a keychain.

Servers are declared in `~/.forge/mcp.json`:

    {"servers": {"github": {"command": "npx",
                            "args": ["-y", "@modelcontextprotocol/server-github"],
                            "env": {"GITHUB_TOKEN": "{{secret:GITHUB_TOKEN}}"},
                            "enabled": true}}}
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge.tools.base import ToolContext, ToolResult, ToolSpec

CONFIG = Path.home() / ".forge" / "mcp.json"
SECRETS = Path.home() / ".forge" / "secrets.json"
PROTOCOL = "2024-11-05"
CALL_TIMEOUT = 90.0
SECRET = re.compile(r"\{\{secret:([A-Za-z0-9_]+)\}\}")


# ------------------------------------------------------------------ secrets --
def get_secret(name: str) -> str | None:
    """OS keychain first, environment second, the fallback file last."""
    try:
        import keyring
        value = keyring.get_password("forge", name)
        if value:
            return value
    except Exception:                                       # noqa: BLE001
        pass
    value = os.environ.get(f"FORGE_SECRET_{name.upper()}")
    if value:
        return value
    try:
        return json.loads(SECRETS.read_text(encoding="utf-8")).get(name)
    except Exception:                                       # noqa: BLE001
        return None


def resolve(value: Any) -> Any:
    """Substitute {{secret:NAME}} in a string, or in every string of a dict."""
    if isinstance(value, dict):
        return {k: resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v) for v in value]
    if not isinstance(value, str):
        return value
    return SECRET.sub(lambda m: get_secret(m.group(1)) or "", value)


# ------------------------------------------------------------------- config --
@dataclass
class Server:
    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    problem: str = ""

    def to_dict(self) -> dict:
        return {"command": self.command, "args": self.args,
                "env": self.env, "enabled": self.enabled}


def load_servers(path: Path | None = None) -> dict[str, Server]:
    path = path or CONFIG
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                       # noqa: BLE001
        return {}
    out: dict[str, Server] = {}
    for name, entry in (raw.get("servers") or {}).items():
        if not isinstance(entry, dict):
            continue
        server = Server(
            name=name,
            command=str(entry.get("command") or ""),
            args=[str(a) for a in (entry.get("args") or [])],
            env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
            enabled=bool(entry.get("enabled", True)),
        )
        if not server.command:
            server.problem = "no command"
        out[name] = server
    return out


def save_servers(servers: dict[str, Server], path: Path | None = None) -> None:
    path = path or CONFIG
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"servers": {n: s.to_dict() for n, s in servers.items()}}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=2), encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------- client --
class MCPError(Exception):
    pass


class MCPClient:
    """One live server process. Start it, handshake, then talk."""

    def __init__(self, server: Server):
        self.server = server
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._reader: asyncio.Task | None = None
        self.tools: list[dict] = []
        self.info: dict = {}

    async def start(self) -> None:
        if self._proc is not None:
            return
        env = {**os.environ, **resolve(self.server.env)}
        argv = [self.server.command, *self.server.args]
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
        except FileNotFoundError:
            raise MCPError(f"'{self.server.command}' is not installed.") from None
        self._reader = asyncio.create_task(self._pump())
        await self.request("initialize", {
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "forge", "version": "0.1"},
        })
        await self._send({"jsonrpc": "2.0",
                          "method": "notifications/initialized", "params": {}})
        listed = await self.request("tools/list", {})
        self.tools = list(listed.get("tools") or [])
        self.info = listed.get("serverInfo") or {}

    async def _pump(self) -> None:
        assert self._proc and self._proc.stdout
        while True:
            raw = await self._proc.stdout.readline()
            if not raw:
                for future in self._pending.values():
                    if not future.done():
                        future.set_exception(MCPError("the server exited"))
                return
            try:
                message = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            future = self._pending.pop(message.get("id", -1), None)
            if future is None or future.done():
                continue
            if "error" in message:
                future.set_exception(
                    MCPError(str(message["error"].get("message", "server error"))))
            else:
                future.set_result(message.get("result") or {})

    async def _send(self, body: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError("the server is not running")
        self._proc.stdin.write((json.dumps(body) + "\n").encode())
        await self._proc.stdin.drain()

    async def request(self, method: str, params: dict) -> dict:
        await self.start() if self._proc is None else None
        self._next_id += 1
        ident = self._next_id
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[ident] = future
        await self._send({"jsonrpc": "2.0", "id": ident,
                          "method": method, "params": params})
        try:
            return await asyncio.wait_for(future, timeout=CALL_TIMEOUT)
        finally:
            self._pending.pop(ident, None)

    async def call(self, tool: str, args: dict) -> dict:
        return await self.request("tools/call",
                                  {"name": tool, "arguments": resolve(args)})

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._proc.kill()


# --------------------------------------------------------------------- tool --
class MCPTool:
    """One remote tool, presented like any other Forge tool."""

    def __init__(self, server: str, definition: dict):
        self.server = server
        self.remote = str(definition.get("name") or "")
        self.spec = ToolSpec(
            name=f"{server}.{self.remote}",
            description=str(definition.get("description") or "")[:600],
            parameters=definition.get("inputSchema")
            or {"type": "object", "properties": {}},
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        client = _client_for(self.server)
        if client is None:
            return ToolResult(False, error=f"MCP server '{self.server}' is not configured.")
        await ctx.event("mcp", {"server": self.server, "tool": self.remote})
        try:
            result = await client.call(self.remote, dict(args))
        except MCPError as e:
            return ToolResult(False, error=f"{self.spec.name}: {e}")
        except Exception as e:                              # noqa: BLE001
            return ToolResult(False, error=f"{self.spec.name} failed: {e}")

        text = "\n".join(
            str(block.get("text", ""))
            for block in (result.get("content") or [])
            if isinstance(block, dict) and block.get("type") == "text")
        if result.get("isError"):
            return ToolResult(False, output=text, error="the server reported an error")
        return ToolResult(True, output=text or "(no text returned)")


# ------------------------------------------------------------------ registry --
_clients: dict[str, MCPClient] = {}


def _client_for(server: str) -> MCPClient | None:
    """One process per server, started on first use and reused after that."""
    existing = _clients.get(server)
    if existing is not None:
        return existing
    config = load_servers().get(server)
    if config is None or not config.enabled:
        return None
    client = MCPClient(config)
    _clients[server] = client
    return client


async def close_all() -> None:
    for client in list(_clients.values()):
        await client.close()
    _clients.clear()


def tools_from_config(path: Path | None = None) -> list[MCPTool]:
    """Tools for every enabled server, from the declared definitions only.

    No process is started here - the registry is built synchronously on every
    run, so connecting eagerly would spawn a server per keystroke. Each tool
    connects on its first call instead.
    """
    tools: list[MCPTool] = []
    for server in load_servers(path).values():
        if not server.enabled or server.problem:
            continue
        for definition in _declared(server):
            tools.append(MCPTool(server.name, definition))
    return tools


def _declared(server: Server) -> list[dict]:
    """A tool list cached at add time, so a cold registry still knows names."""
    cache = Path.home() / ".forge" / "mcp-tools.json"
    try:
        return json.loads(cache.read_text(encoding="utf-8")).get(server.name, [])
    except Exception:                                       # noqa: BLE001
        return []


async def discover(name: str) -> list[dict]:
    """Start a server, list its tools, and remember them."""
    config = load_servers().get(name)
    if config is None:
        raise MCPError(f"No server called '{name}'.")
    client = MCPClient(config)
    try:
        await client.start()
        definitions = client.tools
    finally:
        await client.close()

    cache_path = Path.home() / ".forge" / "mcp-tools.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:                                       # noqa: BLE001
        cache = {}
    cache[name] = definitions
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return definitions