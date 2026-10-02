"""Classifier path: closed questions answered without generation.

A request is closed when its caller declares the options (a workflow agent
node with `choices:`). A backend picks one, with a confidence; below the
configured threshold, or naming something not on the list, the answer is
discarded and the model is asked as usual.

Only a stub ships. A real backend (an MLX classifier, a small encoder) is a
class with `name` and `classify`, registered under a name and selected in
config - nothing else here changes:

    from forge.preroute import classifier
    classifier.register_backend("laya", lambda: LayaClassifier(...))
    # ~/.forge/config.json: {"preroute": {"classifier": {"backend": "laya"}}}
"""
from __future__ import annotations

from typing import Callable, Protocol


class Classifier(Protocol):
    name: str

    def classify(self, question: str, choices: list[str]) -> tuple[str, float] | None:
        """(choice, confidence in 0..1), or None to decline."""


class StubClassifier:
    """Declines everything. It exists so the seam is exercised end to end
    without pretending to know answers it does not."""
    name = "stub"

    def classify(self, question: str, choices: list[str]) -> tuple[str, float] | None:
        return None


BACKENDS: dict[str, Callable[[], Classifier]] = {"stub": StubClassifier}
_instances: dict[str, Classifier] = {}


def register_backend(name: str, factory: Callable[[], Classifier]) -> None:
    BACKENDS[name] = factory
    _instances.pop(name, None)


def run(req, cfg: dict):
    from forge.preroute.stage import Answer
    name = cfg.get("backend") or "none"
    if not req.choices or name == "none" or name not in BACKENDS:
        return None
    if name not in _instances:
        _instances[name] = BACKENDS[name]()
    try:
        picked = _instances[name].classify(req.text, list(req.choices))
    except Exception:                                           # noqa: BLE001
        return None
    if not picked:
        return None
    choice, confidence = picked
    if choice not in req.choices or confidence < float(cfg.get("min_confidence", 0.9)):
        return None
    return Answer(choice, "classifier", name)
