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

# Room for the KV cache, the desktop, and whatever else has the GPU open.
HEADROOM_GB = 1.6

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


@dataclass
class Hardware:
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    gpu: str = "unknown"

    @property
    def budget_gb(self) -> float:
        return max(0.0, self.vram_gb - HEADROOM_GB)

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

    def verdict(self, hw: Hardware) -> str:
        if hw.vram_gb <= 0:
            return "unknown"
        if self.size_gb <= hw.budget_gb:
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
    tags: list[str] = field(default_factory=list)
    quants: list[Quant] = field(default_factory=list)

    def best(self, hw: Hardware) -> Quant | None:
        """The largest quantisation that still fits on the GPU.

        A bigger quant of a model that fits beats a smaller quant of one that
        does not, so this never reaches for something it would have to spill.
        """
        fitting = [q for q in self.quants if q.verdict(hw) == "fits"]
        return max(fitting, key=lambda q: q.size_gb) if fitting else None

    def params(self) -> str:
        m = SIZE.search(self.id)
        return f"{m.group(1)}B" if m else ""

    def to_dict(self, hw: Hardware) -> dict:
        pick = self.best(hw)
        return {
            "id": self.id, "author": self.author, "downloads": self.downloads,
            "likes": self.likes, "trending": self.trending,
            "updated": self.updated, "params": self.params(),
            "tags": [t for t in self.tags if ":" not in t][:8],
            "quants": [{"label": q.label, "size_gb": q.size_gb,
                        "verdict": q.verdict(hw)} for q in self.quants],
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


async def card(model_id: str, limit: int = 2600) -> str:
    """The README, which is where a model actually says what it is for."""
    url = f"https://huggingface.co/{model_id}/raw/main/README.md"
    try:
        async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"}) as client:
            r = await client.get(url, timeout=30.0)
            if r.status_code != 200:
                return ""
            text = r.text
    except Exception:                                           # noqa: BLE001
        return ""
    text = re.sub(r"^---.*?---", "", text, count=1, flags=re.S)    # front matter
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)               # images
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:limit]
