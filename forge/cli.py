"""Command line: run a workflow, list what is available, check the setup."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from forge.library import load_agents
from forge.harness.graph import WorkflowError, from_dict, load
from forge.harness.runner import Runner
from forge.llm import Engine
from forge.tools.registry import build_registry

HOME = Path.home() / ".forge"
RUNS = HOME / "runs"
WORKFLOWS = Path("workflows")

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"
GREEN, RED, YELLOW, CYAN = "\033[32m", "\033[31m", "\033[33m", "\033[36m"


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


async def pick_model(engine: Engine, requested: str | None) -> str:
    installed = await engine.installed_models()
    if not installed:
        raise SystemExit("No models are installed. Run: ollama pull qwen3:8b")
    if requested:
        if requested in installed:
            return requested
        matches = [m for m in installed if m.startswith(requested)]
        if matches:
            return matches[0]
        raise SystemExit(f"'{requested}' is not installed. Available:\n  " +
                         "\n  ".join(installed))
    # Prefer a mid-sized instruct model over the largest one: on a local box the
    # big model is usually slower than it is better for agent work.
    for prefix in ("qwen3:8b", "qwen3", "llama3.1", "mistral"):
        for m in installed:
            if m.startswith(prefix):
                return m
    return installed[0]


async def cmd_run(args: argparse.Namespace) -> int:
    path = Path(args.workflow)
    if not path.exists() and (WORKFLOWS / f"{args.workflow}.yaml").exists():
        path = WORKFLOWS / f"{args.workflow}.yaml"
    try:
        wf = load(path)
    except WorkflowError as e:
        print(f"{RED}That workflow cannot run:{RESET} {e}")
        return 1

    inputs = {}
    for pair in args.input or []:
        key, _, value = pair.partition("=")
        inputs[key.strip()] = value.strip()
    for name, description in wf.inputs.items():
        if name not in inputs:
            inputs[name] = input(f"{CYAN}{name}{RESET} ({description}): ").strip()

    engine = Engine()
    if not await engine.available():
        print(f"{RED}Ollama is not running.{RESET} Start it and try again.")
        return 1

    router = None
    if args.model == "auto":
        # Route per step from the capability store instead of one model for
        # the whole run. Seeded first so the store reflects this machine now.
        from forge.routing import Router, RoutingStore
        from forge.routing import seed as routing_seed
        store = RoutingStore()
        await routing_seed.sync(store, engine)
        router = Router(store)
        model = ""
    else:
        model = await pick_model(engine, args.model)

    run_id = new_run_id()
    run_dir = RUNS / run_id
    workspace = Path(args.workspace) if args.workspace else run_dir / "workspace"

    print()
    print(f"{BOLD}{wf.name}{RESET}")
    shown = model or "chosen per step by the capability router"
    print(f"{DIM}model {shown}  ·  workspace {workspace}{RESET}")
    print()

    runner = Runner(wf, engine=engine, tools=build_registry(workspace),
                    workspace=workspace, run_dir=run_dir,
                    default_model=model, context_window=args.context,
                    inputs=inputs, router=router)

    queue = runner.log.subscribe()
    printer = asyncio.create_task(_print_events(queue))
    try:
        state = await runner.run()
    finally:
        await asyncio.sleep(0.15)
        printer.cancel()
        runner.log.unsubscribe(queue)
        await engine.aclose()

    colour = GREEN if state.status == "done" else RED
    print()
    print(f"{colour}{state.status.upper()}{RESET}  "
          f"{DIM}{state.tokens_in:,} in / {state.tokens_out:,} out  ·  "
          f"{run_dir}{RESET}")
    if workspace.exists() and any(workspace.iterdir()):
        print(f"{DIM}files in {workspace}{RESET}")
    return 0 if state.status == "done" else 1


async def _print_events(queue: asyncio.Queue) -> None:
    streaming = False
    while True:
        event = await queue.get()
        kind, data = event["kind"], event["data"]
        if kind == "node.start":
            if streaming:
                print()
            streaming = False
            print(f"{BOLD}→ {data.get('title') or data['id']}{RESET} "
                  f"{DIM}({data['kind']}){RESET}")
        elif kind == "node.text":
            sys.stdout.write(data["t"])
            sys.stdout.flush()
            streaming = True
        elif kind == "tool.start":
            if streaming:
                print()
            streaming = False
            args_preview = ", ".join(f"{k}={str(v)[:40]}" for k, v in
                                     list(data.get("args", {}).items())[:2])
            print(f"  {CYAN}⚙ {data['tool']}{RESET} {DIM}{args_preview}{RESET}")
        elif kind == "tool.done":
            mark = f"{GREEN}ok{RESET}" if data.get("ok") else f"{RED}{data.get('error','failed')}{RESET}"
            print(f"    {mark}")
        elif kind == "node.warning":
            print(f"  {YELLOW}! {data['message']}{RESET}")
        elif kind == "node.end":
            if streaming:
                print()
            streaming = False
            if data["status"] == "failed":
                print(f"  {RED}failed: {data.get('error','')}{RESET}")
            elif data["status"] == "skipped":
                print(f"  {DIM}skipped{RESET}")
        elif kind == "run.error":
            print(f"{RED}{data['message']}{RESET}")


async def cmd_check(args: argparse.Namespace) -> int:
    engine = Engine()
    print()
    if not await engine.available():
        print(f"{RED}Ollama is not running.{RESET}")
        print(f"{DIM}Start it, then run this again.{RESET}")
        await engine.aclose()
        return 1
    print(f"{GREEN}Ollama is running.{RESET}")
    models = await engine.installed_models()
    print(f"\n{BOLD}Models{RESET}")
    for m in models:
        try:
            info = await engine.info(m)
            caps = ", ".join(sorted(info.capabilities)) or "-"
            print(f"  {m}\n    {DIM}context {info.max_context:,} · {caps}{RESET}")
        except Exception:
            print(f"  {m}  {DIM}(details unavailable){RESET}")
    print(f"\n{BOLD}Agents{RESET}")
    for name, a in load_agents()[0].items():
        print(f"  {name:<12} {DIM}{a.description}{RESET}")
    from forge.tools.registry import build_registry as _b
    print(f"\n{BOLD}Tools{RESET}")
    print("  " + ", ".join(_b(Path(".")).names()))
    print()
    await engine.aclose()
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    if not WORKFLOWS.exists():
        print(f"{DIM}No workflows folder here.{RESET}")
        return 0
    print()
    for p in sorted(WORKFLOWS.glob("*.yaml")):
        try:
            wf = load(p)
            print(f"  {BOLD}{p.stem}{RESET}  {DIM}{wf.description}{RESET}")
        except WorkflowError as e:
            print(f"  {RED}{p.stem}{RESET}  {DIM}broken: {e}{RESET}")
    print()
    return 0


async def cmd_routing(args: argparse.Namespace) -> int:
    """Seed, inspect and interrogate the capability router."""
    from forge.routing import (NoEligibleEngine, Router, RoutingStore,
                               TaskSpec, complexity_of)
    from forge.routing import seed as routing_seed

    store = RoutingStore(args.db) if args.db else RoutingStore()

    if args.action == "seed":
        engine = Engine()
        try:
            result = await routing_seed.sync(store, engine)
        finally:
            await engine.aclose()
        for name in result["registered"]:
            print(f"  {GREEN}✓{RESET} {name}")
        for name in result["disabled"]:
            print(f"  {DIM}✗ {name} (unreachable, disabled){RESET}")
        if not result["registered"]:
            print(f"{YELLOW}Nothing reachable. Is Ollama running, or a CLI "
                  f"installed?{RESET}")
        return 0

    if args.action == "engines":
        rows = store.engines()
        if not rows:
            print(f"{DIM}No engines registered. Run: forge routing seed{RESET}")
            return 0
        for r in rows:
            mark = {"enabled": GREEN + "●", "disabled": YELLOW + "●",
                    "deprecated": DIM + "●"}[r.status] + RESET
            print(f"  {mark} {BOLD}{r.engine_id}{RESET}  "
                  f"{DIM}{r.adapter} · ctx {r.context_window:,} · {r.status}"
                  f"{' → ' + r.replaced_by if r.replaced_by else ''}{RESET}")
        return 0

    if args.action == "explain":
        router = Router(store)
        task = TaskSpec(task_type=args.task_type,
                        complexity=complexity_of(args.complexity),
                        context_tokens=args.context,
                        requested_by="cli-explain")
        try:
            decision = router.route(task)
        except NoEligibleEngine as e:
            print(f"{RED}{e}{RESET}")
            return 1
        print(f"\n{BOLD}→ {decision.engine_id}{RESET}  "
              f"{DIM}score {decision.score:.4f} · decision logged as "
              f"{decision.decision_id}{RESET}\n")
        print(f"{DIM}weights at complexity {task.effort():.2f}:{RESET} " +
              ", ".join(f"{k}={v:.2f}"
                        for k, v in decision.breakdown["weights"].items()))
        for c in decision.breakdown["candidates"]:
            sig = ", ".join(f"{k}={v}" for k, v in c["signals"].items())
            print(f"  {c['score']:.4f}  {c['engine_id']}  {DIM}{sig}{RESET}")
        for e in decision.breakdown["excluded"]:
            print(f"  {DIM}excluded  {e['engine_id']}: {e['reason']}{RESET}")
        return 0

    if args.action == "failures":
        modes = store.failure_modes()
        if not modes:
            print(f"{DIM}No failures recorded yet.{RESET}")
            return 0
        for m in modes:
            print(f"  {m['occurrences']:>4}× {BOLD}{m['engine_id']}{RESET} "
                  f"{DIM}{m['task_type']} · {m['failure_kind'] or '?'} · "
                  f"last {m['last_seen']}{RESET}")
        return 0
    return 1


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        wf = load(args.workflow)
    except WorkflowError as e:
        print(f"{RED}✗{RESET} {e}")
        return 1
    print(f"{GREEN}✓{RESET} {wf.name}: {len(wf.nodes)} nodes, no problems found.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forge", description="Local agent runtime.")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run a workflow.")
    r.add_argument("workflow")
    r.add_argument("--input", "-i", action="append", metavar="KEY=VALUE")
    r.add_argument("--model", "-m")
    r.add_argument("--workspace", "-w")
    r.add_argument("--context", "-c", type=int, default=16384)

    sub.add_parser("check", help="Check Ollama, models, agents and tools.")
    sub.add_parser("list", help="List workflows in ./workflows.")

    v = sub.add_parser("validate", help="Check a workflow file for problems.")
    v.add_argument("workflow")

    rt = sub.add_parser("routing",
                        help="Capability routing: seed engines, inspect, explain.")
    rt.add_argument("action", choices=["seed", "engines", "explain", "failures"])
    rt.add_argument("--task-type", default="general")
    rt.add_argument("--complexity", default="medium",
                    help="low, medium, high, or a number 0..1")
    rt.add_argument("--context", type=int, default=4096,
                    help="tokens of context the task needs")
    rt.add_argument("--db", default="", help="alternate routing database path")

    args = parser.parse_args(argv)
    if args.command == "run":
        return asyncio.run(cmd_run(args))
    if args.command == "check":
        return asyncio.run(cmd_check(args))
    if args.command == "list":
        return cmd_list(args)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "routing":
        return asyncio.run(cmd_routing(args))
    return 1


if __name__ == "__main__":
    sys.exit(main())
