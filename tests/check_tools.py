"""Tool-layer checks. No model, no network, no GPU - runs in under a second."""
import asyncio
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from forge.tools import files
from forge.tools.shell import RunCommand
from forge.tools.base import ToolContext, parse_args

fails = 0


def check(label, ok, extra=""):
    global fails
    if not ok:
        fails += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {label:26} {extra}")


# --- argument parsing -------------------------------------------------------
# The exact escaping a real local model produced, which silently wrote
# unparseable Python to disk before the guard existed.
args = parse_args('name: write_file\npath: a.py\ncontent: x = \\"hi\\"')
check("unescapes model quotes", args["content"] == 'x = "hi"', repr(args["content"]))

args2 = parse_args(r'content: p = re.compile(r"\d+")')
check("keeps regex escapes", r"\d+" in args2["content"], repr(args2["content"]))

args3 = parse_args('{"name": "read_file", "path": "a.py"}')
check("still parses real json", args3.get("path") == "a.py", repr(args3))

# --- syntax gate ------------------------------------------------------------
check("rejects bad python", files.check_syntax("a.py", 'x = \\"hi\\"') is not None)
check("accepts good python", files.check_syntax("a.py", 'x = "hi"') is None)
check("rejects bad json", files.check_syntax("a.json", "{nope}") is not None)
check("ignores unknown types", files.check_syntax("a.txt", 'anything \\" here') is None)


async def main():
    with tempfile.TemporaryDirectory() as d:
        ws = pathlib.Path(d)
        tools = {t.spec.name: t for t in files.build(ws)}
        ctx = ToolContext(workspace=ws, run_id="t")

        r = await tools["write_file"].run({"path": "bad.py", "content": 'x = \\"hi\\"'}, ctx)
        check("broken file not written",
              (not r.ok) and not (ws / "bad.py").exists(), r.error[:52])

        r = await tools["write_file"].run({"path": "ok.py", "content": "x = 1\n"}, ctx)
        check("good file written", r.ok and (ws / "ok.py").exists())

        r = await tools["write_file"].run({"path": "ok.py", "content": "y = 2\n"}, ctx)
        check("no clobber", not r.ok, r.error[:44])

        # A file this node never read - it appeared on disk some other way.
        (ws / "outside.py").write_text("a = 1\n", encoding="utf-8")
        r = await tools["edit_file"].run(
            {"path": "outside.py", "old_text": "a = 1", "new_text": "a = 2"}, ctx)
        check("edit needs read first", not r.ok, r.error[:44])

        await tools["read_file"].run({"path": "outside.py"}, ctx)
        r = await tools["edit_file"].run(
            {"path": "outside.py", "old_text": "a = 1", "new_text": "a = 2"}, ctx)
        check("edit after read",
              r.ok and "a = 2" in (ws / "outside.py").read_text())

        r = await tools["edit_file"].run(
            {"path": "outside.py", "old_text": "a = 2", "new_text": "a = ("}, ctx)
        check("breaking edit refused",
              (not r.ok) and (ws / "outside.py").read_text().strip() == "a = 2",
              r.error[:44])

        # Indentation drift is the most common reason a small model's edit
        # misses, and it should still land.
        (ws / "ind.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        await tools["read_file"].run({"path": "ind.py"}, ctx)
        r = await tools["edit_file"].run(
            {"path": "ind.py", "old_text": "return 1", "new_text": "return 2"}, ctx)
        check("whitespace-tolerant edit",
              r.ok and "return 2" in (ws / "ind.py").read_text(), r.error[:40])

        r = await tools["read_file"].run({"path": "../../etc/passwd"}, ctx)
        check("path escape blocked", not r.ok, r.error[:38])

        # run_command: shell syntax needs shell: true and never switches a
        # shell on by itself, because shell mode checks only the first word.
        # Quotes reach the program unwrapped, and a | or ; inside them is text.
        run = RunCommand()
        py = f'"{sys.executable}"'
        pipe = f'{py} -c "print(chr(98)); print(chr(97))" | sort'
        r = await run.run({"command": pipe}, ctx)
        check("pipe needs shell: true",
              (not r.ok) and "shell: true" in (r.error or ""), (r.error or "")[:40])
        r = await run.run({"command": pipe, "shell": True}, ctx)
        check("shell: true runs pipe",
              r.ok and r.output.split() == ["a", "b"], repr(r.output[:20]))
        r = await run.run({"command": f'{py} -c "print(42)"'}, ctx)
        check("quoted -c prints 42", r.ok and r.output.strip() == "42",
              repr(r.output[:20]))
        # The ; and | here are inside quotes, so this must run by exec, not
        # be handed to a shell that would happen to cope with them.
        modes = []

        async def emit(kind, data):
            if kind == "command" and data.get("state") == "start":
                modes.append(data["shell"])

        seen = ToolContext(workspace=ws, run_id="t", emit=emit)
        r = await run.run({"command": f'{py} -c "import sys; print(sys.argv[1])" '
                                      f'"a b|c"'}, seen)
        check("quoted arg arrives whole",
              r.ok and r.output.strip() == "a b|c" and modes == [False],
              repr(r.output[:20]) + f" shell={modes}")


# --- failure output reaches the model ------------------------------------
from forge.tools.base import ToolResult
r = ToolResult(False, output="ERROR: file or directory not found: test_x.py",
               error="'pytest' failed with exit code 4.")
seen = r.for_model()
check("failure keeps output", "file or directory not found" in seen, seen[:60])
check("failure keeps error", "exit code 4" in seen)
check("success is plain", ToolResult(True, output="5 passed").for_model() == "5 passed")


asyncio.run(main())
print("\nOK" if not fails else f"\n{fails} FAILURES")
sys.exit(1 if fails else 0)
