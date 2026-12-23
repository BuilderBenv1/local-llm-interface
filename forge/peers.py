"""Peer messaging between agent handles, with durable logs.

Agents in this codebase are role definitions, not resident processes, so
delivery cannot be a live push - and does not need to be. peer_send writes
the message to the state database and returns; that row IS the send. The
next time any run starts an agent node for the addressed handle, its
undelivered messages are injected at the top of the task and marked
delivered. Replies go through the same tool, land in both threads by
construction (a thread is everything a handle sent or received), and reach
the original sender the next time IT runs. Nothing here is fire-and-forget:
if delivery never happens, the row still says who said what to whom, and
the threads are readable from the CLI and the API.

The sender's identity comes from ToolContext.settings["agent"], which the
runner sets per node (and delegation sets per child). Ask-mode chats have
no agent identity and send as 'ask'.
"""
from __future__ import annotations

from typing import Any

from forge import state
from forge.tools.base import ToolContext, ToolResult, ToolSpec

# The handle ask-mode chats send as. It is no library agent, but replies to
# a chat's message must still be accepted.
ASK = "ask"


class PeerStore:
    def __init__(self, path=None):
        self._db = state.connect(path)

    def close(self) -> None:
        self._db.close()

    def send(self, *, from_agent: str, to_agent: str, body: str,
             in_reply_to: str | None = None, run_id: str = "") -> str:
        if in_reply_to:
            r = self._db.execute(
                "SELECT msg_id FROM peer_messages WHERE msg_id = ?",
                (in_reply_to,)).fetchone()
            if r is None:
                raise KeyError(f"No message '{in_reply_to}' to reply to.")
        msg_id = state.new_id()[:12]
        self._db.execute(
            "INSERT INTO peer_messages (msg_id, from_agent, to_agent, body, "
            "in_reply_to, run_id) VALUES (?, ?, ?, ?, ?, ?)",
            (msg_id, from_agent, to_agent, body, in_reply_to or None, run_id))
        self._db.commit()
        return msg_id

    def undelivered(self, to_agent: str) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM peer_messages WHERE to_agent = ? AND "
            "delivered_at IS NULL ORDER BY created_at, rowid", (to_agent,))]

    def mark_delivered(self, msg_ids: list[str]) -> list[str]:
        """Claim the messages for delivery and return the ids this call won.

        The read in undelivered() and this write are separate statements, so
        two nodes for one handle starting together can both read the same
        rows. The `delivered_at IS NULL` condition makes the claim itself
        the arbiter: only one UPDATE per message changes a row, and the
        caller injects only what its own UPDATE changed."""
        claimed = []
        for msg_id in msg_ids:
            cur = self._db.execute(
                "UPDATE peer_messages SET delivered_at = CURRENT_TIMESTAMP "
                "WHERE msg_id = ? AND delivered_at IS NULL", (msg_id,))
            if cur.rowcount == 1:
                claimed.append(msg_id)
        self._db.commit()
        return claimed

    def thread(self, agent: str, limit: int = 100) -> list[dict]:
        """The canonical thread: everything this handle sent or received."""
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM peer_messages WHERE to_agent = ? OR from_agent = ? "
            "ORDER BY created_at, rowid LIMIT ?", (agent, agent, limit))]

    def handles(self) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT agent, COUNT(*) AS messages, "
            "SUM(CASE WHEN direction = 'in' AND delivered_at IS NULL "
            "    THEN 1 ELSE 0 END) AS waiting FROM ("
            "  SELECT to_agent AS agent, delivered_at, 'in' AS direction "
            "  FROM peer_messages "
            "  UNION ALL "
            "  SELECT from_agent, delivered_at, 'out' FROM peer_messages"
            ") GROUP BY agent ORDER BY agent")]


def deliver(agent: str, path=None) -> list[dict]:
    """Fetch and mark this handle's undelivered messages - called by the
    runner at the moment an agent node for the handle starts."""
    store = PeerStore(path)
    try:
        inbox = store.undelivered(agent)
        if not inbox:
            return []
        claimed = set(store.mark_delivered([m["msg_id"] for m in inbox]))
        return [m for m in inbox if m["msg_id"] in claimed]
    finally:
        store.close()


def render_inbox(inbox: list[dict]) -> str:
    lines = ["## Messages from other agents", ""]
    for m in inbox:
        lines.append(f"[{m['msg_id']}] from {m['from_agent']}: {m['body']}")
    lines += ["", "To answer one, use the peer_send tool with "
              "to: <the sender> and reply_to: <the id in brackets>."]
    return "\n".join(lines)


class PeerSend:
    spec = ToolSpec(
        name="peer_send",
        description=("Send a message to another agent by handle. It is "
                     "stored durably and delivered the next time that agent "
                     "runs."),
        parameters={
            "type": "object",
            "properties": {
                "to": {"type": "string",
                       "description": "The agent handle, e.g. reviewer."},
                "message": {"type": "string", "description": "What to say."},
                "reply_to": {"type": "string",
                             "description": "Optional id of the message this "
                                            "answers."},
            },
            "required": ["to", "message"],
        },
    )

    def __init__(self, path=None):
        self._path = path

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        to_agent = str(args.get("to", "")).strip()
        body = str(args.get("message", "")).strip()
        reply_to = str(args.get("reply_to", "")).strip() or None
        if not to_agent or not body:
            return ToolResult(False, error="peer_send needs to: and message:.")
        sender = str(ctx.settings.get("agent") or ASK)
        if to_agent == sender:
            return ToolResult(False, error="That is your own handle. Name "
                                           "the agent you want to reach.")
        # Delivery happens when a node for the handle runs, so a handle no
        # agent answers to is a message that never arrives. Refuse it here
        # rather than report it sent.
        from forge.library import load_agents
        known = set(load_agents()[0])
        if to_agent not in known and to_agent != ASK:
            return ToolResult(False, error=(
                f"No agent called '{to_agent}'. Available: "
                f"{', '.join(sorted(known))}."))
        store = PeerStore(self._path)
        try:
            msg_id = store.send(from_agent=sender, to_agent=to_agent,
                                body=body, in_reply_to=reply_to,
                                run_id=ctx.run_id)
        except KeyError as e:
            return ToolResult(False, error=str(e.args[0]))
        finally:
            store.close()
        return ToolResult(True, output=(
            f"Sent to {to_agent} as message {msg_id}. It is stored and will "
            f"reach {to_agent} the next time it runs."),
            data={"msg_id": msg_id, "to": to_agent})
