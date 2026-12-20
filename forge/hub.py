"""Hugging Face as a source of local models, filtered by what this box can run.

A model that does not fit in VRAM is not a slower version of one that does - it
is several times slower, because every token drags the layers that did not fit
across the PCIe bus. So size against the actual card is the first question asked
about any candidate, before anything about how good it is supposed to be.
"""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

API = "https://huggingface.co/api"

# What the desktop, the driver and whatever else has the GPU open want back.
# This part of the reserve does not move with the model.
DESKTOP_RESERVE_GB = 1.0
# The rest of it is the KV cache, which does move with the model: it scales
# with layers and heads, and a 27B wants several times what a 7B does. One
# flat figure charged every model the same 1.6GB - about right for a 7B, and
# roughly a third of what a 27B at 8k actually takes. That is how a 10.35GB
# build of a 27B came to be reported as fitting a 12GB card, and then didn't.
# Linear in parameters is crude, since KV really tracks layers x kv_heads,
# but it lands close enough across the 7B-to-30B range this gets asked about.
KV_GB_PER_7B_AT_8K = 0.55
DEFAULT_CONTEXT_K = 8

QUANT = re.compile(r"(IQ\d[_A-Z0-9]*|Q\d[_A-Z0-9]*|BF16|F16|F32)", re.I)
PART = re.compile(r"-\d{5}-of-\d{5}")
# Files shipped alongside a model that are not the model: vision projectors,
# draft models for speculative decoding, LoRA adapters. Counting one of these
# as a quantisation makes a 27B look like it fits in under a gigabyte.
NOT_A_MODEL = re.compile(r"mmproj|projector|draft|adapter|lora|vocab")
# The smallest real quantisation of a model is around a fifth of its largest;
# companion files sit an order of magnitude below that.
COMPANION_RATIO = 0.08
SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")
# The YAML header of a model card, which is where a repo states its lineage.
FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


def kv_cache_gb(params_b: float = 0.0,
                context_k: int = DEFAULT_CONTEXT_K) -> float:
    """What the KV cache will want, before a single weight is loaded."""
    if params_b <= 0:
        params_b = 7.0            # size unknown; charged as a small model
    return KV_GB_PER_7B_AT_8K * (params_b / 7.0) * (context_k / DEFAULT_CONTEXT_K)


@dataclass
class Hardware:
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    gpu: str = "unknown"

    @property
    def budget_gb(self) -> float:
        """The ceiling: what a model could have if it needed no KV cache.

        A display figure and an upper bound. What any particular model may
        actually occupy is budget_for(), which is always smaller.
        """
        return max(0.0, self.vram_gb - DESKTOP_RESERVE_GB)

    def budget_for(self, params_b: float = 0.0,
                   context_k: int = DEFAULT_CONTEXT_K) -> float:
        """What the weights may occupy once this model's KV cache is paid for."""
        return max(0.0, self.budget_gb - kv_cache_gb(params_b, context_k))

    def to_dict(self) -> dict:
        return {"gpu": self.gpu, "vram_gb": self.vram_gb,
                "ram_gb": self.ram_gb, "budget_gb": round(self.budget_gb, 1)}


def hardware() -> Hardware:
    hw = Hardware()
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        rows = (out.stdout or "").strip().splitlines()
        if rows:
            name, _, mib = rows[0].partition(",")
            hw.gpu = name.strip()
            hw.vram_gb = round(float(mib.strip()) / 1024, 1)
    except Exception:                                           # noqa: BLE001
        pass                                 # no NVIDIA card, or no driver
    try:
        if sys.platform == "win32":
            # Win32_VideoController reports VRAM through a 32-bit field and so
            # lies about anything above 4GB; memory is read separately here.
            # wmic is gone from current Windows 11 builds; CIM is the
            # replacement and is present on anything this would run on.
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                capture_output=True, text=True, timeout=20)
            digits = re.findall(r"\d{6,}", out.stdout or "")
            if digits:
                hw.ram_gb = round(int(digits[0]) / 1024 ** 3, 1)
        else:
            hw.ram_gb = round(
                os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
                / 1024 ** 3, 1)
    except Exception:                                           # noqa: BLE001
        pass
    return hw


@dataclass
class Quant:
    file: str
    label: str
    size_gb: float

    def verdict(self, hw: Hardware, params_b: float = 0.0,
                context_k: int = DEFAULT_CONTEXT_K) -> str:
        if hw.vram_gb <= 0:
            return "unknown"
        if self.size_gb <= hw.budget_for(params_b, context_k):
            return "fits"                   # entirely on the GPU
        if self.size_gb <= hw.ram_gb * 0.7:
            return "spills"                 # runs, but partly through system RAM
        return "too big"


@dataclass
class Candidate:
    id: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    trending: float = 0.0
    updated: str = ""
    pipeline_tag: str = ""
    tags: list[str] = field(default_factory=list)
    quants: list[Quant] = field(default_factory=list)

    def best(self, hw: Hardware,
             context_k: int = DEFAULT_CONTEXT_K) -> Quant | None:
        """The largest quantisation that still fits on the GPU.

        A bigger quant of a model that fits beats a smaller quant of one that
        does not, so this never reaches for something it would have to spill.
        """
        params_b = self.params_b()
        fitting = [q for q in self.quants
                   if q.verdict(hw, params_b, context_k) == "fits"]
        return max(fitting, key=lambda q: q.size_gb) if fitting else None

    def params(self) -> str:
        m = SIZE.search(self.id)
        return f"{m.group(1)}B" if m else ""

    def params_b(self) -> float:
        """Parameter count in billions, for sizing the KV reserve.

        Taken from the repo name where it says. Where it does not, the largest
        artefact in the repo is the best proxy available: a 16-bit build runs
        about two bytes to the parameter, and half its size is close enough to
        choose a reserve with.
        """
        m = SIZE.search(self.id)
        if m:
            return float(m.group(1))
        biggest = max((q.size_gb for q in self.quants), default=0.0)
        return round(biggest / 2, 1)

    def to_dict(self, hw: Hardware,
                context_k: int = DEFAULT_CONTEXT_K) -> dict:
        params_b = self.params_b()
        pick = self.best(hw, context_k)
        return {
            "id": self.id, "author": self.author, "downloads": self.downloads,
            "likes": self.likes, "trending": self.trending,
            "updated": self.updated, "params": self.params(),
            "pipeline_tag": self.pipeline_tag,
            "tags": [t for t in self.tags if ":" not in t][:8],
            "budget_gb": round(hw.budget_for(params_b, context_k), 2),
            "quants": [{"label": q.label, "size_gb": q.size_gb,
                        "verdict": q.verdict(hw, params_b, context_k)}
                       for q in self.quants],
            "pick": ({"label": pick.label, "size_gb": pick.size_gb,
                      "pull": f"hf.co/{self.id}:{pick.label}"} if pick else None),
            "runnable": pick is not None,
        }


def quant_of(filename: str) -> str:
    stem = Path(PART.sub("", filename)).stem
    hits = QUANT.findall(stem)
    return hits[-1].upper() if hits else stem.split("-")[-1].upper()


async def _get(client: httpx.AsyncClient, path: str, **params: Any) -> Any:
    r = await client.get(f"{API}{path}", params=params, timeout=30.0)
    r.raise_for_status()
    return r.json()


async def search(limit: int = 30, query: str = "",
                 sort: str = "trendingScore") -> list[Candidate]:
    """GGUF models, most active first."""
    async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"}) as client:
        params: dict[str, Any] = {"filter": "gguf", "sort": sort,
                                  "direction": -1, "limit": limit}
        if query:
            params["search"] = query
        raw = await _get(client, "/models", **params)

    out = []
    for item in raw:
        if not item.get("id"):
            continue
        out.append(Candidate(
            id=item["id"], author=item.get("author", ""),
            downloads=int(item.get("downloads") or 0),
            likes=int(item.get("likes") or 0),
            trending=float(item.get("trendingScore") or 0),
            updated=(item.get("lastModified") or "")[:10],
            pipeline_tag=item.get("pipeline_tag") or "",
            tags=list(item.get("tags") or []),
        ))
    return out


async def enrich(candidates: list[Candidate], concurrency: int = 6) -> list[Candidate]:
    """Fill in each model's quantisations and their sizes, which search omits."""
    gate = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"}) as client:
        async def one(c: Candidate) -> None:
            async with gate:
                try:
                    tree = await _get(client, f"/models/{c.id}/tree/main")
                except Exception:                               # noqa: BLE001
                    return
            seen: dict[str, Quant] = {}
            for f in tree:
                path = f.get("path", "")
                low = path.lower()
                if not low.endswith(".gguf") or NOT_A_MODEL.search(low):
                    continue
                # A split model lists one part per file; what matters is the
                # whole thing, so parts are summed rather than counted.
                label = quant_of(path)
                size = round(float(f.get("size") or 0) / 1e9, 2)
                if label in seen:
                    seen[label].size_gb = round(seen[label].size_gb + size, 2)
                else:
                    seen[label] = Quant(file=path, label=label, size_gb=size)
            # Companion files are not always named recognisably - a vision
            # tower may just be "-vision-bf16". They are, however, always tiny
            # beside the model they ship with, so anything under a small
            # fraction of the largest artefact is treated as not-the-model.
            # Matching on "vision" by name would throw out real VLMs instead.
            quants = sorted(seen.values(), key=lambda q: q.size_gb)
            if quants:
                floor = quants[-1].size_gb * COMPANION_RATIO
                quants = [q for q in quants if q.size_gb >= floor]
            c.quants = quants

        await asyncio.gather(*(one(c) for c in candidates))
    return candidates


def front_matter(text: str) -> tuple[dict[str, list[str]], str]:
    """The card's YAML header, and the prose after it.

    Only flat keys and simple lists are read, which is all a model card puts
    up there and all that is wanted from it. Every value comes back as a list
    because base_model is written both ways - one repo per line under the key,
    or a single repo beside it.
    """
    m = FRONT.match(text)
    if not m:
        return {}, text
    fields: dict[str, list[str]] = {}
    key = ""
    for line in m.group(1).splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        if item.startswith("- ") and key:
            fields[key].append(item[2:].strip().strip("\"'"))
        elif ":" in line and not line[:1].isspace():
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip().strip("\"'")
            fields[key] = [value] if value else []
    return fields, text[m.end():]


@dataclass
class Card:
    """A model card, read for the two things a judge cannot infer.

    What a repo is a quantisation *of* decides whether it is a new model or
    the same weights over again, and the pipeline it declares decides whether
    it is a language model at all.
    """
    text: str = ""
    base_model: list[str] = field(default_factory=list)
    pipeline_tag: str = ""


async def card(model_id: str, limit: int = 2600) -> Card:
    """The README, which is where a model actually says what it is for."""
    url = f"https://huggingface.co/{model_id}/raw/main/README.md"
    try:
        async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"}) as client:
            r = await client.get(url, timeout=30.0)
            if r.status_code != 200:
                return Card()
            text = r.text
    except Exception:                                           # noqa: BLE001
        return Card()
    fields, body = front_matter(text)
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)               # images
    body = re.sub(r"\n{3,}", "\n\n", body)
    return Card(text=body.strip()[:limit],
                base_model=fields.get("base_model", []),
                pipeline_tag=(fields.get("pipeline_tag") or [""])[0])
