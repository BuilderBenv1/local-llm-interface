"""HTTP tools - what makes real automations possible.

Blocks private and loopback addresses by default. An agent that can call
"any URL" on a machine that is also running local services can be talked into
calling those services, so the default is deny and the workflow has to opt in
per host.
"""
from __future__ import annotations

import ipaddress
import json
import socket
from typing import Any
from urllib.parse import urlparse

import httpx

from forge.tools.base import ToolContext, ToolResult, ToolSpec

MAX_BODY = 60_000


def _host_is_private(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False                      # unresolvable; the request will fail anyway
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast):
            return True
    return False


class HttpRequest:
    spec = ToolSpec(
        name="http_request",
        description=("Make an HTTP request to a public URL. Use this to call "
                     "APIs, send webhooks, or fetch data."),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL including https://"},
                "method": {"type": "string",
                           "description": "GET, POST, PUT, PATCH or DELETE. Default GET."},
                "headers": {"type": "object", "description": "Request headers."},
                "body": {"type": "string",
                         "description": "Request body. JSON is sent as JSON."},
            },
            "required": ["url"],
        },
    )

    def __init__(self, allow_hosts: list[str] | None = None,
                 allow_private: bool = False, timeout: float = 45.0):
        # None means "any public host". A list restricts to exactly those hosts.
        self.allow_hosts = [h.lower() for h in allow_hosts] if allow_hosts else None
        self.allow_private = allow_private
        self.timeout = timeout

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = str(args.get("url", "")).strip()
        if not url:
            return ToolResult(False, error="No URL was given.")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ToolResult(False, error="Only http:// and https:// URLs are allowed.")
        host = (parsed.hostname or "").lower()
        if not host:
            return ToolResult(False, error="That URL has no host.")

        if self.allow_hosts is not None and host not in self.allow_hosts:
            return ToolResult(False, error=(
                f"'{host}' is not in this workflow's allowed hosts: "
                f"{', '.join(self.allow_hosts)}."))
        if not self.allow_private and _host_is_private(host):
            return ToolResult(False, error=(
                f"'{host}' is a private or local address. This workflow is not "
                f"allowed to call internal services."))

        method = str(args.get("method") or "GET").upper()
        if method not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"):
            return ToolResult(False, error=f"'{method}' is not a supported method.")

        headers = args.get("headers") or {}
        if isinstance(headers, str):
            try:
                headers = json.loads(headers)
            except json.JSONDecodeError:
                headers = {}
        headers.setdefault("User-Agent", "Forge/0.1")

        body = args.get("body")
        kwargs: dict[str, Any] = {"headers": headers}
        if body:
            if isinstance(body, (dict, list)):
                kwargs["json"] = body
            else:
                text = str(body).strip()
                if text.startswith(("{", "[")):
                    try:
                        kwargs["json"] = json.loads(text)
                    except json.JSONDecodeError:
                        kwargs["content"] = text
                else:
                    kwargs["content"] = text

        await ctx.event("http", {"method": method, "url": url})
        try:
            async with httpx.AsyncClient(timeout=self.timeout,
                                         follow_redirects=True) as client:
                r = await client.request(method, url, **kwargs)
        except httpx.TimeoutException:
            return ToolResult(False, error=f"{url} did not respond within "
                                           f"{self.timeout:.0f} seconds.")
        except httpx.HTTPError as e:
            return ToolResult(False, error=f"The request failed: {e}")

        text = r.text
        if len(text) > MAX_BODY:
            text = text[:MAX_BODY] + f"\n\n... [{len(r.text) - MAX_BODY} more characters]"

        summary = f"HTTP {r.status_code} {r.reason_phrase}\n\n{text}"
        ok = r.status_code < 400
        return ToolResult(
            ok, output=summary,
            data={"status": r.status_code,
                  "content_type": r.headers.get("content-type", "")},
            error="" if ok else f"The server returned {r.status_code}.",
        )
