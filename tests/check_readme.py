"""The README's commands and routes exist.

A rewrite of cli.py and app.py once dropped the approvals, jobs, peers and
moa commands, the routing override actions and eleven routes, and nothing
noticed: each feature's own check exercised its module, never its entry
points. The names are read from the README rather than listed here, so the
two cannot drift: a command the README advertises must parse, and a route it
documents must be on the app.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.cli import build_parser                                 # noqa: E402
from forge.server.app import create_app                            # noqa: E402

README = (Path(__file__).resolve().parents[1] / "README.md").read_text(
    encoding="utf-8")

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


def subparsers(parser):
    """The parser's subcommands, by name."""
    for action in parser._actions:
        if action.__class__.__name__ == "_SubParsersAction":
            return action.choices
    return {}


def action_choices(parser):
    """The choices of a subcommand's `action` positional, if it has one."""
    for action in parser._actions:
        if action.dest == "action" and action.choices:
            return set(action.choices)
    return None


print("commands the README advertises")
# `forge jobs add --every 30m` in prose, `python -m forge.cli run ...` in the
# quick start. The word after the command is checked too when the command
# takes an action from a fixed set, so a dropped action is caught as well as
# a dropped command.
mentions = re.findall(r"`forge ([a-z][a-z-]*)(?: ([a-z][a-z-]*))?", README)
mentions += re.findall(r"python -m forge(?:\.cli)? ([a-z][a-z-]*)()", README)
check("the README advertises commands", len(mentions) >= 5, str(mentions))
commands = subparsers(build_parser())
for command, word in sorted(set(mentions)):
    sub = commands.get(command)
    label = f"forge {command}" + (f" {word}" if word else "")
    if sub is None:
        check(f"{label} exists", False, f"no '{command}' command")
        continue
    choices = action_choices(sub)
    if word and choices is not None:
        check(f"{label} exists", word in choices,
              f"'{word}' is not one of {sorted(choices)}")
    else:
        check(f"{label} exists", True)

print("\nroutes the README documents")
documented = set(re.findall(r"`(GET|POST|PUT|PATCH|DELETE) (/api/[^`\s]*)`",
                            README))
check("the README documents routes", len(documented) >= 20,
      f"only {len(documented)} found")
served = set()
for route in create_app().routes:
    for method in getattr(route, "methods", None) or ():
        served.add((method, route.path))
for method, path in sorted(documented, key=lambda r: (r[1], r[0])):
    check(f"{method} {path}", (method, path) in served, "not on the app")

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
