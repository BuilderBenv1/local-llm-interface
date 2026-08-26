"""Sizing a Hugging Face repo, which is where the wrong answers hide.

Two real failures are pinned here: a vision tower counted as a quantisation,
which made a 27B model look like it fitted in under a gigabyte; and a split
model counted per part instead of as a whole.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.hub import COMPANION_RATIO, Candidate, Hardware, Quant, quant_of  # noqa: E402

fails = []


def check(label, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {label:34} {'' if ok else f'{got!r} != {want!r}'}")
    if not ok:
        fails.append(label)


def sized(files):
    """Mirror of the collapsing enrich() does, so it can be tested without HTTP."""
    from forge.hub import NOT_A_MODEL, PART  # noqa: F401
    seen = {}
    for path, size in files:
        low = path.lower()
        if not low.endswith(".gguf") or NOT_A_MODEL.search(low):
            continue
        label = quant_of(path)
        if label in seen:
            seen[label].size_gb = round(seen[label].size_gb + size, 2)
        else:
            seen[label] = Quant(file=path, label=label, size_gb=size)
    quants = sorted(seen.values(), key=lambda q: q.size_gb)
    if quants:
        floor = quants[-1].size_gb * COMPANION_RATIO
        quants = [q for q in quants if q.size_gb >= floor]
    return quants


print("quant labels")
check("plain quant", quant_of("Qwen3.8-27B-Q4_K_M.gguf"), "Q4_K_M")
check("unsloth dynamic", quant_of("Qwen3.8-27B-UD-IQ1_M.gguf"), "IQ1_M")
check("part suffix stripped", quant_of("model-Q8_0-00001-of-00003.gguf"), "Q8_0")

print("\ncompanion files")
vision = sized([
    ("Qwen3.8-27B-Q4_K_M.gguf", 16.81),
    ("Qwen3.8-27B-Q2_K.gguf", 10.86),
    ("Qwen3.8-27B-vision-bf16.gguf", 0.93),      # a vision tower, not a quant
])
check("vision tower dropped", [q.label for q in vision], ["Q2_K", "Q4_K_M"])

named = sized([
    ("model-Q4_K_M.gguf", 16.81),
    ("mmproj-model-bf16.gguf", 0.93),
    ("model-draft-Q4_0.gguf", 1.68),
])
check("mmproj and draft dropped", [q.label for q in named], ["Q4_K_M"])

print("\nsplit models")
split = sized([
    ("big-Q8_0-00001-of-00002.gguf", 14.5),
    ("big-Q8_0-00002-of-00002.gguf", 14.55),
])
check("parts summed, not counted", [(q.label, q.size_gb) for q in split],
      [("Q8_0", 29.05)])

print("\nfit against the card")
hw = Hardware(vram_gb=12.0, ram_gb=31.6, gpu="test")
check("usable budget", hw.budget_gb, 10.4)
check("comfortably under", Quant("f", "Q4", 9.8).verdict(hw), "fits")
check("just over VRAM", Quant("f", "Q4", 10.9).verdict(hw), "spills")
check("beyond RAM too", Quant("f", "Q8", 29.05).verdict(hw), "too big")

c = Candidate(id="x/Model-27B-GGUF", quants=[
    Quant("a", "IQ2_XXS", 6.2), Quant("b", "Q2_K_XL", 9.83),
    Quant("c", "Q4_K_M", 16.81)])
best = c.best(hw)
check("largest that still fits", (best.label, best.size_gb), ("Q2_K_XL", 9.83))
check("params read from name", c.params(), "27B")
check("nothing fits on a small card",
      c.best(Hardware(vram_gb=4.0, ram_gb=8.0)), None)

print("\n" + ("FAILED: " + ", ".join(fails) if fails else "OK"))
sys.exit(1 if fails else 0)
