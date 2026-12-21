"""Prove the run did something.

`verify` alone passes whether or not any work happened, and comparing against
git HEAD is not enough either - a tree with unrelated uncommitted work looks
busy no matter what the run does. So the state is snapshotted when the build
starts and compared when it ends.

    python scripts/changed.py snapshot
    python scripts/changed.py check
"""
import hashlib
import sys
from pathlib import Path

MARKER = Path(__file__).resolve().parent.parent / ".changed-snapshot"
ROOTS = ("forge", "tests")
SKIP = {"__pycache__", ".pytest_cache"}


def digests() -> dict[str, str]:
    out: dict[str, str] = {}
    for root in ROOTS:
        base = Path(root)
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if any(part in SKIP for part in p.parts):
                continue
            out[p.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    now = digests()

    if mode == "snapshot":
        MARKER.write_text(
            "\n".join(f"{k} {v}" for k, v in now.items()), encoding="utf-8")
        print(f"snapshot: {len(now)} files")
        return 0

    if not MARKER.exists():
        print("No snapshot. Run `changed.py snapshot` before the build.")
        return 1

    before = {}
    for line in MARKER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            path, _, digest = line.partition(" ")
            before[path] = digest
    MARKER.unlink(missing_ok=True)

    modified = [k for k, v in now.items() if k in before and before[k] != v]
    added = [k for k in now if k not in before]
    deleted = [k for k in before if k not in now]

    for k in modified:
        print(f"modified {k}")
    for k in added:
        print(f"added    {k}")
    for k in deleted:
        print(f"deleted  {k}")
    if not (modified or added or deleted):
        print("Nothing under forge/ or tests/ changed. The run did no work.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())