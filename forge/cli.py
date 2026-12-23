"""Command line: run a workflow, chat in a folder, check the setup."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from forge import delegation
from forge.library import load_agents
from forge.harness.graph import WorkflowError, from_dict, load
from forge.harness.runner import Runner
from forge.llm import Engine
from forge.tools.base import ToolContext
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
        # Imported models carry a registry prefix (hf.co/author/Model-GGUF:Q4),
        # so a bare name almost never starts the string. Match anywhere in it.
        low = requested.lower()
        matches = [m for m in installed
                   if m.startswith(requested) or low in m.lower()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise SystemExit(f"'{requested}' is ambiguous:\n  " +
                             "\n  ".join(matches))
        raise SystemExit(f"'{requested}' is not installed. Available:\n  " +
                         "\n  ".join(installed))
    # Prefer a mid-sized instruct model over the largest one: on a local box the
    # big model is usually slower than it is better for agent work.
    for prefix in ("qwen3:8b", "9b", "qwen3", "8b", "llama3.1", "mistral"):
        for m in installed:
            if prefix.lower() in m.lower():
                return m
    return installed[0]


async def cmd_chat(args: argparse.Namespace) -> int:
    """Talk to a model in a folder, with tools, on a leash."""
    from forge import chat as chatmod

    engine = Engine()
    if not await engine.available():
        print(f"{RED}Ollama is not running.{RESET} Start it and try again.")
        return 1
    try:
        model = await pick_model(engine, args.model)
    except SystemExit as e:
        print(f"{RED}{e}{RESET}")
        await engine.aclose()
        return 1

    c = chatmod.new_chat(model=model, think=args.think)
    try:
        workspace = chatmod.set_workspace(c, args.workspace or str(Path.cwd()))
    except ValueError as e:
        print(f"{RED}{e}{RESET}")
        await engine.aclose()
        return 1
    chatmod.save(c)

    # Built once and reused. The read-before-edit tracker lives on the registry,
    # and a tracker that resets every turn makes every edit cost an extra read.
    registry = build_registry(workspace, shell=args.shell,
                              allow_overwrite=args.overwrite)
    host = chatmod.ChatHost(engine, registry, model, args.context)
    delegation.register_tools(registry, host)
    names = ([n.strip() for n in args.tools.split(",") if n.strip()]
             if args.tools else
             ["read_file", "search", "write_file", "edit_file", "list_files",
              "run_command", "http_request", "remember",
              "fetch_stored_result", "peer_send",
              "delegate", "list_children", "steer", "stop_child", "collect"])
    tools = registry.subset(names)
    ctx = ToolContext(workspace=workspace, run_id=c.id)

    print()
    print(f"{BOLD}chat{RESET} {DIM}{model} · {workspace}{RESET}")
    print(f"{DIM}tools: {', '.join(t.spec.name for t in tools)}{RESET}")
    print(f"{DIM}/pins  /forget <n>  /quit{RESET}\n")

    while True:
        try:
            line = input(f"{CYAN}you{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/pins":
            if not c.pinned:
                print(f"  {DIM}nothing pinned{RESET}")
            for i, p in enumerate(c.pinned, 1):
                print(f"  {DIM}{i}. {p}{RESET}")
            continue
        if line.startswith("/forget"):
            _, _, num = line.partition(" ")
            try:
                print(f"  {DIM}forgot: {c.pinned.pop(int(num) - 1)}{RESET}")
            except (ValueError, IndexError):
                print(f"  {DIM}usage: /forget <number>{RESET}")
            continue

        def on_text(t: str) -> None:
            sys.stdout.write(t)
            sys.stdout.flush()

        async def on_event(kind: str, data: dict) -> None:
            if kind == "tool.start":
                preview = ", ".join(f"{k}={str(v)[:50]}"
                                    for k, v in
                                    list(data.get("args", {}).items())[:2])
                print(f"\n  {CYAN}⚙ {data['tool']}{RESET} {DIM}{preview}{RESET}")
            elif kind == "tool.done":
                mark = (f"{GREEN}ok{RESET}" if data.get("ok")
                        else f"{RED}{data.get('error', 'failed')}{RESET}")
                print(f"    {mark}")
            elif kind == "text.reset":
                print(f"\r{' ' * 70}\r", end="")
            elif kind == "compacting":
                print(f"\n  {YELLOW}compacted to {data.get('turns')} turns{RESET}")
            elif kind == "pin":
                print(f"  {YELLOW}pinned: {data.get('fact')}{RESET}")

        print()
        try:
            await chatmod.send(c, line, engine, tools, ctx, model=model,
                               context_window=args.context,
                               max_tool_calls=args.max_tool_calls,
                               on_text=on_text, on_event=on_event)
        except Exception as e:                                  # noqa: BLE001
            print(f"\n{RED}{e}{RESET}")
        print("\n")

    # A child outliving the chat would keep talking to a model nobody is
    # reading, so they are stopped here rather than left running.
    await delegation.reap(host)
    await engine.aclose()
    print(f"{DIM}chat {c.id} · workspace {workspace}{RESET}")
    return 0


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
        elif kind == "node.text.reset":
            # That turn was a tool call, not output. The model has already
            # streamed the fenced block; blank the line before the call prints.
            if streaming:
                print(f"\r{' ' * 70}\r", end="")
            streaming = False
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


async def cmd_mcp(args: argparse.Namespace) -> int:
    """Register and inspect MCP servers."""
    from forge import mcp as mcpmod

    if args.action == "list":
        servers = mcpmod.load_servers()
        if not servers:
            print(f"{DIM}No servers. Add one: forge mcp add github --command npx "
                  f"--arg -y --arg @modelcontextprotocol/server-github{RESET}")
            return 0
        for s in servers.values():
            state = GREEN + "on" if s.enabled else DIM + "off"
            print(f"  {state}{RESET} {BOLD}{s.name}{RESET} {DIM}"
                  f"{s.command} {' '.join(s.args)}{RESET}"
                  f"{'  ' + RED + s.problem if s.problem else ''}")
        return 0

    if args.action == "add":
        if not args.name:
            print(f"{RED}Give the server a name.{RESET}")
            return 1
        servers = mcpmod.load_servers()
        if args.name in servers:
            print(f"{RED}'{args.name}' already exists.{RESET}")
            return 1
        servers[args.name] = mcpmod.Server(
            name=args.name, command=args.command or "",
            args=list(args.arg or []))
        mcpmod.save_servers(servers)
        if not args.command:
            print(f"{YELLOW}Saved with no command. Set one before using it.{RESET}")
            return 1
        try:
            found = await mcpmod.discover(args.name)
        except Exception as e:                                  # noqa: BLE001
            print(f"{YELLOW}Added, but it would not start: {e}{RESET}")
            return 1
        print(f"{GREEN}{args.name}{RESET}: {len(found)} tools")
        for t in found:
            print(f"  {DIM}{args.name}.{t.get('name')}{RESET}")
        return 0

    if args.action == "remove":
        servers = mcpmod.load_servers()
        if args.name not in servers:
            print(f"{RED}No server called '{args.name}'.{RESET}")
            return 1
        del servers[args.name]
        mcpmod.save_servers(servers)
        print(f"Removed {args.name}.")
        return 0

    if args.action == "tools":
        if not args.name:
            print(f"{RED}Name the server.{RESET}")
            return 1
        try:
            found = await mcpmod.discover(args.name)
        except Exception as e:                                  # noqa: BLE001
            print(f"{RED}{e}{RESET}")
            return 1
        for t in found:
            print(f"  {BOLD}{args.name}.{t.get('name')}{RESET} "
                  f"{DIM}{str(t.get('description', ''))[:80]}{RESET}")
        return 0

    if args.action == "secret":
        if not args.name:
            print(f"{RED}Name the secret.{RESET}")
            return 1
        import getpass
        value = getpass.getpass(f"{args.name}: ")
        try:
            import keyring
            keyring.set_password("forge", args.name, value)
            where = "the OS keychain"
        except Exception:                                       # noqa: BLE001
            path = HOME / "secrets.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:                                   # noqa: BLE001
                data = {}
            data[args.name] = value
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            where = str(path)
        print(f"{GREEN}Stored{RESET} {args.name} in {where}.")
        return 0
    return 1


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
        patches = store.override_patches()
        for r in rows:
            mark = {"enabled": GREEN + "●", "disabled": YELLOW + "●",
                    "deprecated": DIM + "●"}[r.status] + RESET
            patched = (f" · {YELLOW}overridden:{RESET}{DIM} "
                       + ", ".join(sorted(patches[r.engine_id]))
                       if r.engine_id in patches else "")
            print(f"  {mark} {BOLD}{r.engine_id}{RESET}  "
                  f"{DIM}{r.adapter} · ctx {r.context_window:,} · {r.status}"
                  f"{' → ' + r.replaced_by if r.replaced_by else ''}"
                  f"{patched}{RESET}")
        return 0

    if args.action == "override":
        if not args.engine:
            print(f"{RED}--engine names the engine to patch.{RESET}")
            return 1
        if args.clear:
            try:
                store.clear_override(args.engine)
            except KeyError as e:
                print(f"{RED}{e.args[0]}{RESET}")
                return 1
            print(f"Cleared. '{args.engine}' is back on discovered metadata.")
            return 0
        int_fields = {"context_window", "max_output_tokens",
                      "supports_tools", "supports_thinking"}
        fields: dict = {}
        for pair in args.set or []:
            key, eq, value = pair.partition("=")
            key = key.strip()
            if not eq or not value.strip():
                print(f"{RED}--set takes field=value, got '{pair}'.{RESET}")
                return 1
            value = value.strip()
            if key in int_fields:
                fields[key] = int({"true": 1, "false": 0}.get(value.lower(),
                                                              value))
            else:
                fields[key] = float(value)
        try:
            store.set_override(args.engine, note=args.note, **fields)
        except ValueError as e:
            print(f"{RED}{e.args[0]}{RESET}")
            return 1
        patch = store.override_patches().get(args.engine, {})
        shown = ", ".join(f"{k}={v}" for k, v in sorted(patch.items()))
        print(f"{GREEN}Override saved.{RESET} {args.engine}: {shown}")
        print(f"{DIM}Applied last, on every read - a re-seed cannot undo it. "
              f"'forge routing override --engine {args.engine} --clear' "
              f"removes it.{RESET}")
        return 0

    if args.action == "overrides":
        rows = store.overrides()
        if not rows:
            print(f"{DIM}No overrides. 'forge routing override --engine <id> "
                  f"--set field=value' creates one.{RESET}")
            return 0
        from forge.routing.store import OVERRIDABLE
        for r in rows:
            shown = ", ".join(f"{k}={r[k]}" for k in sorted(OVERRIDABLE)
                              if r[k] is not None)
            note = f" · {r['note']}" if r["note"] else ""
            print(f"  {BOLD}{r['engine_id']}{RESET}  {DIM}{shown}{note}{RESET}")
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

    # ------------------------------------------- capability-gap discovery --
    from forge.routing import discovery

    if args.action == "gaps":
        rows = store.gaps()
        if not rows:
            print(f"{DIM}No capability gaps recorded.{RESET}")
            return 0
        unscanned = set(store.unscanned_gap_task_types())
        for g in rows:
            flag = f" {YELLOW}unscanned{RESET}" if g["task_type"] in unscanned \
                else ""
            print(f"  {BOLD}{g['task_type']}{RESET} {DIM}{g['reason']} · "
                  f"complexity {g['complexity']:.2f} · {g['created_at']}"
                  f"{RESET}{flag}")
        if unscanned:
            print(f"\n{DIM}forge routing discover --task-type <t> scans for "
                  f"candidates.{RESET}")
        return 0

    if args.action == "discover":
        summary = await discovery.scan(store, args.task_type, limit=args.limit)
        if summary.get("error"):
            print(f"{RED}{summary['error']}{RESET}")
            return 1
        print(f"{DIM}budget {summary['budget_gb']}GB · "
              f"{summary['rejected']} rejected{RESET}")
        for c in summary["candidates"]:
            print(f"  {c['rank_score']:.3f}  {BOLD}{c['repo_id']}{RESET} "
                  f"{DIM}{c['format']}/{c['pick']} · {c['size_gb']}GB · "
                  f"{c['license']} · id {c['candidate_id']}{RESET}")
        if summary["candidates"]:
            print(f"\n{DIM}forge routing stage --candidate <id> downloads one "
                  f"into staging.{RESET}")
        else:
            print(f"{YELLOW}Nothing passed the filters. "
                  f"'forge routing rejections --task-type {args.task_type}' "
                  f"shows why.{RESET}")
        return 0

    if args.action == "rejections":
        for c in store.candidates(task_type=args.task_type or None,
                                  status="rejected", limit=30):
            print(f"  {c['repo_id']}  {DIM}{c['reject_reason']}{RESET}")
        return 0

    if args.action == "stage":
        row = await discovery.stage(store, args.candidate)
        print(f"{GREEN}staged{RESET} {row['repo_id']} as {row['ollama_tag']} "
              f"({row['size_gb']}GB)")
        print(f"{DIM}forge routing bench --staged {row['staged_id']} "
              f"benchmarks it against the active baseline.{RESET}")
        return 0

    if args.action == "bench":
        engine = Engine()
        try:
            if not await engine.available():
                print(f"{RED}Ollama is not running.{RESET}")
                return 1
            result = await discovery.evaluate_staged(store, args.staged,
                                                     engine.chat)
            pid = discovery.propose(store, args.staged,
                                    staged_score=result["staged_score"],
                                    baseline_engine_id=result["baseline_engine_id"],
                                    baseline_score=result["baseline_score"])
        finally:
            await engine.aclose()
        base = (f"{result['baseline_score']} ({result['baseline_engine_id']})"
                if result["baseline_score"] is not None else "none - open gap")
        print(f"staged {result['staged_score']}  vs  baseline {base}")
        if pid:
            print(f"{GREEN}Proposal {pid} is open.{RESET} "
                  f"{DIM}forge routing approve --proposal {pid}{RESET}")
        else:
            print(f"{YELLOW}Did not clear the bar; staged model marked "
                  f"rejected.{RESET}")
        return 0

    if args.action == "proposals":
        rows = store.proposals("open")
        if not rows:
            print(f"{DIM}No open proposals.{RESET}")
            return 0
        for p in rows:
            staged_row = store.staged_one(p["staged_id"]) or {}
            base = (f"{p['baseline_score']:.3f} ({p['baseline_engine_id']})"
                    if p["baseline_score"] is not None else "no active baseline")
            print(f"  {BOLD}{staged_row.get('repo_id', '?')}{RESET}  "
                  f"{p['task_type']} · staged {p['staged_score']:.3f} vs "
                  f"{base} · Δ{p['delta']:+.3f}\n"
                  f"    {DIM}{p['license']} · {p['size_gb']}GB · "
                  f"id {p['proposal_id']}{RESET}")
        print(f"\n{DIM}forge routing approve|decline --proposal <id>{RESET}")
        return 0

    if args.action == "approve":
        engine = Engine()
        try:
            final = await discovery.approve(store, args.proposal, engine)
        finally:
            await engine.aclose()
        print(f"{GREEN}Promoted.{RESET} '{final}' is now an active engine "
              f"and will be routed to on merit.")
        return 0

    if args.action == "decline":
        discovery.decline(store, args.proposal, args.note)
        print("Declined. The staged model is marked rejected; "
              "'forge routing discard --staged <id>' frees its disk.")
        return 0

    if args.action == "discard":
        await discovery.discard(store, args.staged)
        print("Discarded: staged tag and files removed.")
        return 0
    return 1


async def cmd_jobs(args: argparse.Namespace) -> int:
    """Scheduled jobs: define, inspect, run and tick."""
    from forge import jobs as jobsmod
    store = jobsmod.JobStore(args.db or None)
    try:
        if args.action == "add":
            if not args.workflow:
                print(f"{RED}--workflow names the workflow to schedule.{RESET}")
                return 1
            inputs = {}
            for pair in args.input or []:
                key, _, value = pair.partition("=")
                inputs[key.strip()] = value.strip()
            try:
                job_id = store.add(
                    name=args.name or args.workflow,
                    workflow_id=args.workflow, inputs=inputs,
                    model=args.model or "",
                    every_seconds=(jobsmod.parse_every(args.every)
                                   if args.every else None),
                    at_time=args.at or None,
                    continuity=args.continuity, monitor=args.monitor)
            except ValueError as e:
                print(f"{RED}{e.args[0]}{RESET}")
                return 1
            schedule = args.every or f"daily at {args.at}"
            print(f"{GREEN}Scheduled.{RESET} {args.name or args.workflow} "
                  f"every {schedule} · id {job_id}")
            return 0

        if args.action == "list":
            rows = store.jobs()
            if not rows:
                print(f"{DIM}No jobs. 'forge jobs add --workflow <id> "
                      f"--every 30m' schedules one.{RESET}")
                return 0
            for j in rows:
                mark = GREEN + "●" if j["enabled"] else DIM + "●"
                schedule = (f"every {j['every_seconds']}s"
                            if j["every_seconds"] else f"daily {j['at_time']}")
                flags = "".join([" continuity" if j["continuity"] else "",
                                 " monitor" if j["monitor"] else ""])
                recent = store.runs(j["job_id"], limit=1)
                last = f" · last {recent[0]['status']}" if recent else ""
                print(f"  {mark}{RESET} {BOLD}{j['name']}{RESET}  "
                      f"{DIM}{j['workflow_id']} · {schedule}{flags}{last} · "
                      f"id {j['job_id']}{RESET}")
            return 0

        if args.action == "tick":
            # One pass over whatever is due: the headless scheduler, for
            # machines that run Forge from cron rather than the server.
            if not store.due():
                print(f"{DIM}Nothing is due.{RESET}")
                return 0
            engine = Engine()
            try:
                for r in await jobsmod.tick(store, engine):
                    colour = RED if r["status"] == "failed" else ""
                    detail = f": {r['error']}" if r.get("error") else ""
                    print(f"  {colour}{r['job']['name']}: {r['status']}"
                          f"{detail}{RESET}")
            finally:
                await engine.aclose()
            return 0

        if not args.id:
            print(f"{RED}--id names the job.{RESET}")
            return 1

        if args.action == "show":
            job = store.get(args.id)
            if job is None:
                print(f"{RED}No job '{args.id}'.{RESET}")
                return 1
            print(f"\n{BOLD}{job['name']}{RESET}  {DIM}{job['workflow_id']}"
                  f"{RESET}\n{DIM}memory:{RESET} {job['memory']}")
            if job["notepad"]:
                print(f"{DIM}notepad:{RESET}\n{job['notepad'].rstrip()}")
            for r in store.runs(args.id, limit=8):
                colour = {"done": GREEN, "no_change": DIM,
                          "failed": RED}.get(r["status"], YELLOW)
                extra = f" · {r['error']}" if r["error"] else ""
                print(f"  {colour}{r['status']:<10}{RESET} "
                      f"{DIM}{r['started_at']}{extra}{RESET}")
            return 0

        if args.action == "run":
            job = store.get(args.id)
            if job is None:
                print(f"{RED}No job '{args.id}'.{RESET}")
                return 1
            engine = Engine()
            try:
                result = await jobsmod.execute(store, job, engine)
            finally:
                await engine.aclose()
            colour = {"done": GREEN, "no_change": DIM}.get(result["status"], RED)
            print(f"{colour}{result['status']}{RESET}  "
                  f"{DIM}run {result['run_id']}{RESET}")
            if result["final_output"]:
                print(result["final_output"][:2000])
            return 0 if result["status"] in ("done", "no_change") else 1

        if args.action == "enable":
            store.set_enabled(args.id, True)
            print("Enabled.")
            return 0
        if args.action == "disable":
            store.set_enabled(args.id, False)
            print("Disabled. The definition and history are kept.")
            return 0
        if args.action == "remove":
            store.remove(args.id)
            print("Removed. Run history is kept.")
            return 0
        return 1
    except KeyError as e:
        print(f"{RED}{e.args[0]}{RESET}")
        return 1
    finally:
        store.close()


def cmd_moa(args: argparse.Namespace) -> int:
    """Mixture-of-Agents virtual engines: define, inspect, cost."""
    from forge import moa as moamod
    from forge.routing import RoutingStore
    store = RoutingStore(args.db) if args.db else RoutingStore()
    try:
        if args.action == "add":
            refs = [r.strip() for r in (args.references or "").split(",")
                    if r.strip()]
            template = (Path(args.template).read_text(encoding="utf-8")
                        if args.template else moamod.DEFAULT_TEMPLATE)
            try:
                store.add_moa(args.name, reference_models=refs,
                              aggregator=args.aggregator, template=template,
                              max_parallel=args.max_parallel)
            except ValueError as e:
                print(f"{RED}{e.args[0]}{RESET}")
                return 1
            print(f"{GREEN}Saved.{RESET} 'moa:{args.name}' joins the fleet "
                  f"at the next seed: forge routing seed")
            return 0

        if args.action == "list":
            configs = store.moa_configs()
            if not configs:
                print(f"{DIM}No mixtures. 'forge moa add --name default "
                      f"--references a,b --aggregator m' defines one.{RESET}")
                return 0
            for c in configs:
                refs = ", ".join(json.loads(c["reference_models"]))
                print(f"  {BOLD}moa:{c['name']}{RESET}\n"
                      f"    {DIM}references {refs}\n"
                      f"    aggregator {c['aggregator']} · "
                      f"fan-out {c['max_parallel']}{RESET}")
            return 0

        if args.action == "remove":
            try:
                store.remove_moa(args.name)
            except KeyError as e:
                print(f"{RED}{e.args[0]}{RESET}")
                return 1
            print("Removed. The engine row is disabled at the next seed; "
                  "its call log is kept.")
            return 0

        if args.action == "calls":
            rows = store.moa_calls(
                moa=f"moa:{args.name}" if args.name else None,
                limit=args.limit)
            if not rows:
                print(f"{DIM}No mixture calls logged yet.{RESET}")
                return 0
            groups: dict[str, list] = {}
            for r in rows:
                groups.setdefault(r["group_id"], []).append(r)
            for calls in groups.values():
                calls = sorted(calls, key=lambda c: c["role"] == "aggregator")
                cost = sum(c["cost"] or 0.0 for c in calls)
                out = sum(c["tokens_out"] or 0 for c in calls)
                head = calls[0]
                print(f"\n{BOLD}{head['moa']}{RESET}  "
                      f"{DIM}{head['created_at']} · {out:,} tokens out · "
                      f"${cost:.4f} · by {head['requested_by'] or '?'}{RESET}")
                for c in calls:
                    mark = GREEN + "✓" if c["ok"] else RED + "✗"
                    price = f" · ${c['cost']:.4f}" if c["cost"] else ""
                    err = f" · {c['error']}" if c["error"] else ""
                    print(f"  {mark}{RESET} {c['role']:<10} {c['model']:<28} "
                          f"{DIM}{c['tokens_out'] or 0:>6} out · "
                          f"{(c['latency_ms'] or 0):>7.0f}ms{price}{err}"
                          f"{RESET}")
            return 0
        return 1
    finally:
        store.close()


def cmd_peers(args: argparse.Namespace) -> int:
    """Cross-agent message threads, read-only."""
    from forge.peers import PeerStore
    store = PeerStore(args.db or None)
    try:
        if not args.agent:
            rows = store.handles()
            if not rows:
                print(f"{DIM}No peer messages yet.{RESET}")
                return 0
            for r in rows:
                waiting = (f" · {YELLOW}{r['waiting']} waiting{RESET}"
                           if r["waiting"] else "")
                print(f"  {BOLD}{r['agent']}{RESET}  "
                      f"{DIM}{r['messages']} messages{RESET}{waiting}")
            print(f"\n{DIM}forge peers <agent> shows a thread.{RESET}")
            return 0
        rows = store.thread(args.agent)
        if not rows:
            print(f"{DIM}No messages involve '{args.agent}'.{RESET}")
            return 0
        for m in rows:
            arrow = f"{m['from_agent']} → {m['to_agent']}"
            reply = f" (re {m['in_reply_to']})" if m["in_reply_to"] else ""
            mark = "" if m["delivered_at"] else f" {YELLOW}undelivered{RESET}"
            print(f"  {DIM}{m['created_at']}{RESET} {BOLD}{arrow}{RESET}"
                  f"{reply}{mark}\n    {m['body']}")
        return 0
    finally:
        store.close()


def cmd_approvals(args: argparse.Namespace) -> int:
    """Agent writes to protected files, held for a person: list the queue,
    show one diff, approve (which applies it) or reject."""
    from forge.approvals import ApprovalStore
    store = ApprovalStore(args.db or None)
    try:
        if not args.write_id:
            rows = store.pending()
            if not rows:
                print(f"{DIM}Nothing is waiting for approval.{RESET}")
                return 0
            for r in rows:
                print(f"  {BOLD}{r['write_id']}{RESET}  {r['display_path']}\n"
                      f"    {DIM}{r['reason']} · {r['tool']} · "
                      f"by {r['requested_by'] or '?'} · {r['created_at']}{RESET}")
            print(f"\n{DIM}forge approvals <id> applies it, --reject refuses "
                  f"it, --show prints its diff.{RESET}")
            return 0

        if args.show:
            row = store.get(args.write_id)
            if row is None:
                print(f"{RED}No pending write '{args.write_id}'.{RESET}")
                return 1
            print(f"{BOLD}{row['display_path']}{RESET}  "
                  f"{DIM}{row['reason']} · {row['status']}{RESET}\n")
            print(row["diff"] or "(new file - no diff)")
            return 0

        try:
            if args.reject:
                store.reject(args.write_id, decided_by="cli", note=args.note)
                print("Rejected. The file was never changed.")
            else:
                target = store.approve(args.write_id, decided_by="cli",
                                       note=args.note)
                print(f"{GREEN}Applied.{RESET} {target}")
        except KeyError as e:
            print(f"{RED}{e.args[0]}{RESET}")
            return 1
        return 0
    finally:
        store.close()


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        wf = load(args.workflow)
    except WorkflowError as e:
        print(f"{RED}✗{RESET} {e}")
        return 1
    print(f"{GREEN}✓{RESET} {wf.name}: {len(wf.nodes)} nodes, no problems found.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Every command and its arguments. Separate from main so a check can
    compare it with what the README advertises."""
    parser = argparse.ArgumentParser(prog="forge", description="Local agent runtime.")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run a workflow.")
    r.add_argument("workflow")
    r.add_argument("--input", "-i", action="append", metavar="KEY=VALUE")
    r.add_argument("--model", "-m")
    r.add_argument("--workspace", "-w")
    r.add_argument("--context", "-c", type=int, default=65536)

    ch = sub.add_parser("chat", help="Talk to a model, with tools, in a folder.")
    ch.add_argument("--workspace", "-w", default="",
                    help="Folder to work in. Defaults to the current one.")
    ch.add_argument("--model", "-m")
    ch.add_argument("--context", "-c", type=int, default=65536)
    ch.add_argument("--max-tool-calls", type=int, default=12)
    ch.add_argument("--shell", action="store_true",
                    help="Allow pipes and redirection.")
    ch.add_argument("--overwrite", action="store_true",
                    help="Let write_file replace existing files.")
    ch.add_argument("--tools", default="", help="Comma-separated tool names.")
    ch.add_argument("--think", action="store_true")

    sub.add_parser("check", help="Check Ollama, models, agents and tools.")
    sub.add_parser("list", help="List workflows in ./workflows.")

    mp = sub.add_parser("mcp", help="Register and inspect MCP servers.")
    mp.add_argument("action", choices=["list", "add", "remove", "tools", "secret"])
    mp.add_argument("name", nargs="?", default="")
    mp.add_argument("--command", default="")
    mp.add_argument("--arg", action="append")

    v = sub.add_parser("validate", help="Check a workflow file for problems.")
    v.add_argument("workflow")

    rt = sub.add_parser("routing",
                        help="Capability routing: seed engines, inspect, "
                             "explain, and gap-driven discovery.")
    rt.add_argument("action", choices=[
        "seed", "engines", "explain", "failures",
        "gaps", "discover", "rejections", "stage", "bench",
        "proposals", "approve", "decline", "discard",
        "override", "overrides"])
    rt.add_argument("--engine", default="", help="engine id to patch")
    rt.add_argument("--set", action="append", metavar="FIELD=VALUE",
                    help="metadata field to override (repeatable)")
    rt.add_argument("--clear", action="store_true",
                    help="remove the override for --engine")
    rt.add_argument("--task-type", default="general")
    rt.add_argument("--complexity", default="medium",
                    help="low, medium, high, or a number 0..1")
    rt.add_argument("--context", type=int, default=4096,
                    help="tokens of context the task needs")
    rt.add_argument("--limit", type=int, default=30,
                    help="repos per search term a discovery scan considers")
    rt.add_argument("--candidate", default="", help="candidate id to stage")
    rt.add_argument("--staged", default="", help="staged model id")
    rt.add_argument("--proposal", default="", help="proposal id to decide")
    rt.add_argument("--note", default="", help="reviewer note on a decision")
    rt.add_argument("--db", default="", help="alternate routing database path")

    jb = sub.add_parser("jobs", help="Scheduled workflow runs that learn "
                                     "between runs.")
    jb.add_argument("action", choices=["add", "list", "show", "run", "tick",
                                       "enable", "disable", "remove"])
    jb.add_argument("--workflow", default="", help="workflow id to schedule")
    jb.add_argument("--name", default="", help="job name")
    jb.add_argument("--every", default="", help="interval: 45s, 30m, 2h, 1d")
    jb.add_argument("--at", default="", help="daily time, HH:MM local")
    jb.add_argument("--input", "-i", action="append", metavar="KEY=VALUE")
    jb.add_argument("--model", "-m", default="",
                    help="model, 'auto' for capability routing")
    jb.add_argument("--continuity", action="store_true",
                    help="inject the previous run's final output")
    jb.add_argument("--monitor", action="store_true",
                    help="skip the LLM when the observed input is unchanged")
    jb.add_argument("--id", default="", help="job id")
    jb.add_argument("--db", default="", help="alternate state database path")

    mo = sub.add_parser("moa", help="Mixture-of-Agents virtual engines.")
    mo.add_argument("action", choices=["add", "list", "remove", "calls"])
    mo.add_argument("--name", default="", help="mixture name (engine is "
                                               "moa:<name>)")
    mo.add_argument("--references", default="",
                    help="comma-separated reference models")
    mo.add_argument("--aggregator", default="",
                    help="the model that synthesises the answer")
    mo.add_argument("--template", default="",
                    help="file with a custom aggregation template "
                         "(must contain {candidates})")
    mo.add_argument("--max-parallel", type=int, default=3,
                    help="reference fan-out bound")
    mo.add_argument("--limit", type=int, default=60,
                    help="rows for the calls listing")
    mo.add_argument("--db", default="", help="alternate routing database path")

    pe = sub.add_parser("peers", help="Cross-agent message threads, "
                                      "read-only.")
    pe.add_argument("agent", nargs="?", default="",
                    help="agent handle whose thread to show")
    pe.add_argument("--db", default="", help="alternate state database path")

    ap = sub.add_parser("approvals",
                        help="Agent writes to protected files, held for you.")
    ap.add_argument("write_id", nargs="?", default="",
                    help="pending write to decide; omit to list the queue")
    ap.add_argument("--reject", action="store_true",
                    help="refuse the write instead of applying it")
    ap.add_argument("--show", action="store_true",
                    help="print the write's diff without deciding")
    ap.add_argument("--note", default="", help="note on the decision")
    ap.add_argument("--db", default="", help="alternate state database path")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return asyncio.run(cmd_run(args))
    if args.command == "chat":
        return asyncio.run(cmd_chat(args))
    if args.command == "check":
        return asyncio.run(cmd_check(args))
    if args.command == "list":
        return cmd_list(args)
    if args.command == "mcp":
        return asyncio.run(cmd_mcp(args))
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "routing":
        return asyncio.run(cmd_routing(args))
    if args.command == "jobs":
        return asyncio.run(cmd_jobs(args))
    if args.command == "moa":
        return cmd_moa(args)
    if args.command == "peers":
        return cmd_peers(args)
    if args.command == "approvals":
        return cmd_approvals(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())