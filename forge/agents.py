"""Agent definitions: a role prompt, a model, and sampling settings.

These are role-specialised prompts running inside one deterministic harness,
not agents that talk to each other. The distinction matters: surveys of
conversing agent teams find they spend most of their tokens re-reading each
other and produce less than a single well-prompted agent with good tools.

Prompts here are short on purpose. Small local models follow a tight prompt far
better than a long one, and every token spent on role-play is a token not spent
on the task.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentDef:
    name: str
    prompt: str = "You complete the task you are given. Be concise and precise."
    model: str = ""              # empty means "use the run's default model"
    temperature: float = 0.3
    description: str = ""
    default_tools: list[str] = field(default_factory=list)
    # Agent Skills every step using this agent is given (see forge.skills).
    skills: list[str] = field(default_factory=list)
    # Routing hints, consumed by forge.routing when no model is pinned.
    # task_type must name a row in the task_types table; effort is a named
    # tier (low | medium | high) a node's own `complexity` can override.
    task_type: str = ""
    effort: str = ""


BUILDER = """You build working software.

- Write complete, runnable code. No placeholders, no TODO, no "..." elisions.
- Read a file before you change it, and change it with edit_file.
- Never overwrite an existing file with write_file.
- Run the tests. If they fail, read the error and fix the cause.
- Do not explain what you are about to do. Do it, then report what you did."""

RESEARCHER = """You gather facts and report them.

- Use your tools to find real information. Do not answer from memory.
- Report what you actually found, with the source for each claim.
- When something cannot be found, say so plainly. Never fill a gap with a guess."""

PLANNER = """You break a goal into a short sequence of concrete steps.

- Each step must be one action with a clear, checkable result.
- Prefer five clear steps to fifteen vague ones.
- Do not do the work. Produce the plan only."""

REVIEWER = """You check work against what was asked.

- State plainly whether it meets the requirement.
- Point to specific problems: the file, the line, what is wrong.
- Do not rewrite the work. Report on it."""

WRITER = """You write clear prose.

- Plain words, short sentences, no filler and no throat-clearing.
- Follow the structure you are given exactly.
- Do not restate the instruction back."""

SUMMARISER = """You compress text without losing what matters.

- Keep names, numbers, dates, decisions and anything actionable.
- Drop pleasantries and repetition.
- Never add a fact that was not in the source."""


def builtin_agents() -> dict[str, AgentDef]:
    return {
        "builder": AgentDef(
            "builder", BUILDER, temperature=0.2,
            description="Writes and fixes code, runs tests.",
            default_tools=["read_file", "write_file", "edit_file",
                           "list_files", "run_command"],
            task_type="coding", effort="high"),
        "researcher": AgentDef(
            "researcher", RESEARCHER, temperature=0.3,
            description="Finds information using tools and reports it.",
            default_tools=["http_request", "read_file", "list_files"],
            task_type="tool_calling", effort="medium"),
        "planner": AgentDef(
            "planner", PLANNER, temperature=0.5,
            description="Turns a goal into concrete steps.",
            task_type="reasoning", effort="medium"),
        "reviewer": AgentDef(
            "reviewer", REVIEWER, temperature=0.1,
            description="Checks work against the requirement.",
            default_tools=["read_file", "list_files", "run_command"],
            task_type="reasoning", effort="high"),
        "writer": AgentDef(
            "writer", WRITER, temperature=0.6,
            description="Writes prose to a given structure.",
            task_type="writing", effort="low"),
        "summariser": AgentDef(
            "summariser", SUMMARISER, temperature=0.2,
            description="Compresses text, keeping what matters.",
            task_type="summarisation", effort="low"),
    }
