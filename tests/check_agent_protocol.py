import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from forge.harness.agent import extract_tool_call, clean_reply

F = "`" * 3

CASES = {
    "canonical":  F + "tool\nname: read_file\npath: a.py\n" + F,
    "bare name":  F + "tool\nlist_files\npath: .\n" + F,
    "fence hdr":  F + "tool read_file\npath: a.py\n" + F,
    "with prose": "Sure, let me look.\n" + F + "tool\nname: list_files\n" + F + "\n",
    "unclosed":   F + "tool\nname: write_file\npath: x.py\ncontent: print(1)",
    "no call":    "All done, the tests pass.",
}

fails = 0
for label, text in CASES.items():
    got = extract_tool_call(text)
    expect_none = label == "no call"
    ok = (got is None) if expect_none else (got is not None and got[0] != "")
    if not ok:
        fails += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {label:11} -> {got}")

multiline = F + "tool\nname: write_file\npath: hello.py\ncontent: line one\nline two\n" + F
name, args = extract_tool_call(multiline)
ok = name == "write_file" and "line two" in args.get("content", "")
fails += 0 if ok else 1
print(f"  {'PASS' if ok else 'FAIL'}  multiline    -> content={args.get('content')!r}")

for label, raw, want in [
    ("stray close", "hi\n\n</think>\n\nthere", "hi\n\n\n\nthere"),
    ("full block",  "<think>musing</think>real", "real"),
]:
    got = clean_reply(raw)
    ok = got.replace("\n", "") == want.replace("\n", "")
    fails += 0 if ok else 1
    print(f"  {'PASS' if ok else 'FAIL'}  {label:11} -> {got!r}")

print("\nOK" if not fails else f"\n{fails} FAILURES")
sys.exit(1 if fails else 0)
