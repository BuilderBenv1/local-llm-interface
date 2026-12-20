"""The suite is a set of self-checking scripts, not pytest modules.

Each one runs its own checks and exits non-zero on failure, which is how they
were written and how they are meant to be run by hand:

    python tests/check_approvals.py

Scripts live under a `check_` prefix so pytest does not import them - a
script's exit during collection aborts the whole session rather than failing
one file. They are driven in a subprocess instead, so each still reports its
own PASS/FAIL lines and a failure cannot take the run down.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent
NAMES = sorted(p.stem for p in SCRIPTS.glob("check_*.py"))

# A script ends by exiting the interpreter, and does it on a line of its own at
# column zero. Matching the whole line rather than the bare text is what keeps
# this file from flagging itself: the string appears here too, but only ever
# indented or inside a literal.
SCRIPT_EXIT = re.compile(r"^sys\.exit\(", re.MULTILINE)


def test_scripts_are_present():
    assert NAMES, f"no check_*.py scripts found in {SCRIPTS}"


def test_no_script_is_masquerading_as_a_test_module():
    """A script named test_*.py is imported by pytest and kills collection.

    This is the check that catches a new one being added under the wrong name,
    which is the likely shape of the mistake.
    """
    offenders = [
        p.name for p in SCRIPTS.glob("test_*.py")
        if SCRIPT_EXIT.search(p.read_text(encoding="utf-8", errors="replace"))
    ]
    assert not offenders, (
        "these are scripts, not test modules - rename to check_*.py: "
        + ", ".join(offenders))


@pytest.mark.parametrize("name", NAMES)
def test_script(name):
    path = SCRIPTS / f"{name}.py"
    result = subprocess.run([sys.executable, str(path)],
                            capture_output=True, text=True,
                            cwd=str(SCRIPTS.parent))
    assert result.returncode == 0, (
        f"{name} failed\n\n--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}")