"""Reading a judge's answer, and deciding what a judge is asked about at all.

Three real failures are pinned here, all from one scan. A 9B judge echoed the
answer template back with its placeholders unfilled and the model sorted to
the top of the list as a "yes". A diffusion model was judged on its merits and
recommended, though `ollama pull` cannot load one. And three builds of a base
already installed were each judged a new model, because nothing in their names
said what they were built from.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge import hub  # noqa: E402
from forge.discover import (ECHO_NOTE, _not_a_language_model,  # noqa: E402
                            _parse, _question)

fails = []


def check(label, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {label:36} {'' if ok else f'{got!r} != {want!r}'}")
    if not ok:
        fails.append(label)


print("a judge that answered")
use, fit, why = _parse(
    "USE: A 27B reasoning model in ternary weights.\n"
    "FIT: yes\n"
    "WHY: It is the first 27B that stays on your card.")
check("use kept", use, "A 27B reasoning model in ternary weights.")
check("fit kept", fit, "yes")
check("why kept", why, "It is the first 27B that stays on your card.")

print("\na judge that echoed the template")
echoed = _parse(
    "USE: <one sentence on what this model is actually good at>\n"
    "FIT: yes\n"
    "WHY: <one sentence, addressed to them, on why it does or does not earn "
    "its place>")
check("no longer a yes", echoed[1], "unknown")
check("says why there is no opinion", echoed[2], ECHO_NOTE)
check("no invented description", echoed[0], "")

half = _parse("USE: A small uncensored model.\nFIT: yes\nWHY: <one sentence>")
check("one unfilled field is enough", half[1], "unknown")

print("\nangle brackets that are not placeholders")
kept = _parse("USE: Fits in <9GB of VRAM.\nFIT: maybe\nWHY: Cheap to try.")
check("a size comparison survives", kept[1], "maybe")

print("\nwhat is not a language model")
check("declared text-to-image", _not_a_language_model(
    {"pipeline_tag": "text-to-image", "tags": ["gguf", "comfyui"]}), True)
check("only tagged text-to-image", _not_a_language_model(
    {"pipeline_tag": "", "tags": ["gguf", "text-to-image"]}), True)
check("image-to-image too", _not_a_language_model(
    {"pipeline_tag": "image-to-image", "tags": []}), True)
# A vision-language model reads images and answers in text. It is a language
# model, it runs under Ollama, and it must not be swept up with the diffusion
# models - which is the whole reason this matches on pipeline, not on "image".
check("a VLM is a language model", _not_a_language_model(
    {"pipeline_tag": "image-text-to-text", "tags": ["vision", "gguf"]}), False)
check("plain text generation", _not_a_language_model(
    {"pipeline_tag": "text-generation", "tags": ["gguf"]}), False)

print("\nwhat the judge is told about lineage")
entry = {"id": "dealignai/Bonsai-2-27B-Ternary-CRACK-GGUF", "params": "27B",
         "downloads": 4210, "likes": 88,
         "quants": [{"label": "Q2_0", "size_gb": 7.21}],
         "pick": {"label": "Q2_0", "size_gb": 7.21}}
asked = _question(entry, hub.Card(
    text="Abliterated ternary build.",
    base_model=["prism-ml/Ternary-Bonsai-2-27B-gguf", "Qwen/Qwen3.8-27B"]),
    "## Already installed here\n\nhf.co/unsloth/qwen3.8-27b-gguf:ud-q4_k_m")
check("base models named", "Quantisation of: prism-ml/Ternary-Bonsai-2-27B-"
      "gguf, Qwen/Qwen3.8-27B" in asked, True)
check("told what to do with it", "not the model" in asked, True)
check("card body still passed", "Abliterated ternary build." in asked, True)

bare = _question(entry, hub.Card(text="An original model."), "who")
check("no lineage, no line", "Quantisation of:" in bare, False)

print("\n" + ("FAILED: " + ", ".join(fails) if fails else "OK"))
sys.exit(1 if fails else 0)
