"""edit_file must accept old_text copied straight out of read_file output.

read_file prints `12: code`; models copy those prefixes verbatim. Without
stripping them no edit can ever match.

Run directly: python tests/check_edit_numbers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.tools.files import _apply_edit, _numbered, _un_number

SRC = "class A:\n    x = 1\n"


def main() -> int:
    assert _numbered("12: class A:")
    assert not _numbered("class A:")
    assert _un_number("12: class A:\n13:     x = 1") == "class A:\n    x = 1"

    mode, out = _apply_edit(SRC, "1: class A:\n2:     x = 1", "class B:\n    x = 2")
    assert mode, "numbered old_text did not match"
    assert "class B" in out and "class A" not in out, out

    # The unnumbered path must be untouched.
    mode, out = _apply_edit(SRC, "class A:", "class C:")
    assert mode in ("exact", "re-indented"), mode
    assert "class C" in out

    # new_text at column 0 replacing an indented block must be re-indented
    # rather than rejected as an unexpected indent.
    mode, out = _apply_edit("class A:\n    x = 1\n", "    x = 1", "x = 2\nx = 3")
    assert mode in ("exact", "re-indented"), mode
    assert out == "class A:\n    x = 2\n    x = 3\n", repr(out)

    # A docstring inside a re-indented block keeps its own layout, and its
    # `Args:` line must not push the code after it a level deeper.
    mode, out = _apply_edit(
        "class A:\n    def f(self, x):\n        return x\n",
        "    def f(self, x):\n        return x",
        'def f(self, x):\n    """Add one.\n\n    Args:\n        x: the value\n'
        '    """\n    return x + 1')
    assert mode == "re-indented", mode
    assert out == ('class A:\n    def f(self, x):\n        """Add one.\n\n'
                   '        Args:\n            x: the value\n        """\n'
                   '        return x + 1\n'), out

    # The replacement's trailing newline survives re-indenting, so the blank
    # line before the next method is not eaten.
    mode, out = _apply_edit(
        "class A:\n    def f(self):\n        return 1\n\n    def g(self):\n"
        "        return 2\n",
        "    def f(self):\n        return 1\n",
        "def f(self):\n    return 3\n")
    assert mode == "re-indented", mode
    assert out == ("class A:\n    def f(self):\n        return 3\n\n"
                   "    def g(self):\n        return 2\n"), out

    # A dedent with no keyword leaves the block, as the model's own indent
    # says; an else at its if's indent is not dedented a second time.
    mode, out = _apply_edit(
        "class A:\n    def f(self, x):\n        return x\n",
        "    def f(self, x):\n        return x",
        "def f(self, x):\n    if x:\n        y = 1\n    else:\n        y = 2\n"
        "    return y")
    assert mode == "re-indented", mode
    assert out == ("class A:\n    def f(self, x):\n        if x:\n"
                   "            y = 1\n        else:\n            y = 2\n"
                   "        return y\n"), out

    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())