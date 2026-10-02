"""Code path: requests a plain Python function answers better than a model.

A handler is registered against the task types it owns. It may also claim
a request by a cheap check on its text, which is how a handler is reached in
chat, where nothing classifies the task type. Either way it can still
decline by returning None, and the request carries on to a model.

Handlers are only consulted when enabled by name in config
(preroute.code.handlers), so registering one changes nothing on its own.
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Handler:
    name: str
    fn: Callable[[str], str | None]
    task_types: set[str] = field(default_factory=set)
    claims: Callable[[str], bool] | None = None


REGISTRY: dict[str, Handler] = {}


def register(name: str, fn: Callable[[str], str | None], *,
             task_types: tuple[str, ...] = (),
             claims: Callable[[str], bool] | None = None) -> Handler:
    h = Handler(name, fn, set(task_types), claims)
    REGISTRY[name] = h
    return h


def run(req, cfg: dict):
    from forge.preroute.stage import Answer
    enabled = set(cfg.get("handlers") or [])
    text = req.text
    for name in sorted(enabled & set(REGISTRY)):
        h = REGISTRY[name]
        owns = req.task_type in h.task_types
        if not owns and not (h.claims and h.claims(text)):
            continue
        try:
            out = h.fn(text)
        except Exception:                                       # noqa: BLE001
            out = None             # a handler that breaks declines; the model answers
        if out is not None:
            return Answer(out, "code", name)
    return None


# ------------------------------------------------------- the one example --
# Arithmetic: models are slow and unreliable at it, Python is neither.
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_EXPR = re.compile(r"^\s*(?:what(?:'s| is)\s+)?([-+*/%().\d\s^x×÷]+?)\s*[?=]?\s*$",
                   re.IGNORECASE)


def _expression(text: str) -> str | None:
    m = _EXPR.match(text)
    if not m:
        return None
    expr = m.group(1).replace("^", "**").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr)
    if not re.search(r"\d", expr) or not re.search(r"[-+*/%]", expr.strip().lstrip("-+")):
        return None                # a bare number is not a question
    return expr


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
            raise ValueError("too large")        # 9**9**9 must not hang the server
        return _OPS[type(node.op)](left, right)
    raise ValueError("not arithmetic")


def arithmetic(text: str) -> str | None:
    expr = _expression(text)
    if expr is None:
        return None
    try:
        value = _eval(ast.parse(expr.strip(), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        value = int(value) if value.is_integer() and abs(value) < 1e15 else round(value, 10)
    return f"{expr.strip()} = {value}"


register("arithmetic", arithmetic, task_types=("arithmetic",),
         claims=lambda text: _expression(text) is not None)
