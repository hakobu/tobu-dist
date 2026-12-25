#!/usr/bin/env python3
"""Strix Halo + Radeon AI PRO R9700: is everything there that the second GPU needs? Reads sysfs only, touches no GPU.

  python3 -I engines/mistral5-nano-gfx1151/server/nemo_card.py [--context 393216]

The server asks the same before it starts with TOBU_NEMO_SPLIT_R9700=1. A problem means: it starts on Strix Halo alone.
A warning means: it starts with the card, but not on what the numbers in the guide were measured with.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1024**3
R9700 = 0x7551                              # PCI device id of the only card this was tested with
LANE_GBS = {2.5: 0.25, 5.0: 0.5, 8.0: 0.985, 16.0: 1.969, 32.0: 3.938}  # GB/s per lane and direction, after line coding
PCIE_GEN = {2.5: "1.0", 5.0: "2.0", 8.0: "3.0", 16.0: "4.0", 32.0: "5.0"}
TESTED_LINK = (8.0, 4)                      # PCIe 3.0 x4: what the OCuLink cable of the test machine really runs at
TESTED_KERNEL = "7.0"
# GiB on the card without KV cache and hot experts, as the driver counts it: weights 6.6, the rest working memory,
# picture encoder and the driver itself
CARD_BASE_GIB = 14.4
CARD_SPARE_GIB = 1.0                        # the engine leaves this free
HOT_MIN_GIB = 2.0
KV_BYTES_PER_TOKEN = 11520
EXPERTS_GIB = 50.0                          # experts and their working memory in the shared memory


@dataclass
class Gpu:
    index: int                              # ROCR_VISIBLE_DEVICES counts like this
    arch: str
    device_id: int
    pci: str
    dev: Path


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    link: str = ""

    @property
    def ok(self) -> bool:
        return not self.problems

    def lines(self) -> list[str]:
        return ([f"  {x}" for x in self.facts] + [f"  WARNING: {x}" for x in self.warnings]
                + [f"  PROBLEM: {x}" for x in self.problems])


def _read(p: Path) -> str:
    try:
        return p.read_text().strip()
    except OSError:
        return ""


def _gib(p: Path) -> float | None:
    v = _read(p)
    return int(v) / GIB if v.isdigit() else None


def gpus(root: Path = Path("/")) -> list[Gpu]:
    """All GPUs in the order in which ROCm counts them."""
    base = root / "sys/class/kfd/kfd/topology/nodes"
    out: list[Gpu] = []
    nodes = [n for n in base.iterdir() if n.name.isdigit()] if base.is_dir() else []
    for n in sorted(nodes, key=lambda q: int(q.name)):
        if _read(n / "gpu_id") in ("", "0"):
            continue                        # the processor
        props = dict(ln.split(None, 1) for ln in _read(n / "properties").splitlines() if " " in ln)
        ver, loc = int(props.get("gfx_target_version", "0")), int(props.get("location_id", "0"))
        pci = f"{int(props.get('domain', '0')):04x}:{loc >> 8 & 0xff:02x}:{loc >> 3 & 0x1f:02x}.{loc & 7}"
        out.append(Gpu(len(out), f"gfx{ver // 10000}{ver // 100 % 100:x}{ver % 100:x}", int(props.get("device_id", "0")),
                       pci, root / "sys/bus/pci/devices" / pci))
    return out


def igpu_index(root: Path = Path("/")) -> int | None:
    """Place of the built-in GPU if there is more than one GPU, else None (nothing to choose)."""
    found = gpus(root)
    if len(found) < 2:
        return None
    return next((g.index for g in found if g.arch == "gfx1151"), None)


def slowest_link(dev: Path) -> tuple[float, int] | None:
    """Speed (GT/s) and lanes of the narrowest place between the processor and the card. The card's own entry is not
    enough: it has a switch on board and shows 32 GT/s x16 behind any cable."""
    worst: tuple[float, int] | None = None
    here = dev.resolve()
    while here.name.count(":") == 2:
        try:
            link = float(_read(here / "current_link_speed").split()[0]), int(_read(here / "current_link_width"))
        except (IndexError, ValueError):
            link = None
        if link and link[1] > 0 and (worst is None or bandwidth(link) < bandwidth(worst)):
            worst = link
        here = here.parent
    return worst


def bandwidth(link: tuple[float, int]) -> float:
    return LANE_GBS.get(link[0], link[0] * 0.123) * link[1]


def link_name(link: tuple[float, int]) -> str:
    return f"PCIe {PCIE_GEN.get(link[0], '?')} x{link[1]}"


def slow_link(link: tuple[float, int]) -> str:
    """Warning for a link slower than the tested one, seen under load; "" if it is as fast."""
    if bandwidth(link) >= bandwidth(TESTED_LINK) - 0.01:
        return ""
    return f"link {link_name(link)} is slower than the tested {link_name(TESTED_LINK)}: reading prompts suffers most"


class LinkWatch(threading.Thread):
    """The fastest state of the link while the model is loaded: that is what it can do."""

    def __init__(self, root: Path = Path("/"), every_s: float = 0.2):
        super().__init__(daemon=True)
        self.best: tuple[float, int] | None = None
        self.every_s, self.stop = every_s, threading.Event()
        self.dev = next((g.dev for g in gpus(root) if g.arch == "gfx1201"), None)

    def run(self):
        while self.dev is not None:
            link = slowest_link(self.dev)
            if link and (self.best is None or bandwidth(link) > bandwidth(self.best)):
                self.best = link
            if self.stop.wait(self.every_s):
                return

    def end(self) -> tuple[float, int] | None:
        self.stop.set()
        if self.is_alive():
            self.join(2)
        return self.best


def check(kv_tokens: int, hot_gib: float, route_file: str = "", root: Path = Path("/")) -> Report:
    r = Report()
    found = gpus(root)
    igpu = next((g for g in found if g.arch == "gfx1151"), None)
    card = next((g for g in found if g.device_id == R9700), None) or next((g for g in found if g.arch == "gfx1201"), None)
    if not igpu:
        r.problems.append("no Strix Halo GPU (gfx1151) found: is the amdgpu driver loaded, does /dev/kfd exist?")
    if not card:
        r.problems.append("no Radeon AI PRO R9700 found: card powered and plugged in before the machine was switched on? "
                          "`lspci | grep -i vga` has to list it")
    if not igpu or not card:
        return r

    name = "Radeon AI PRO R9700" if card.device_id == R9700 else f"{card.arch}, device 0x{card.device_id:04x}"
    total, used = _gib(card.dev / "mem_info_vram_total"), _gib(card.dev / "mem_info_vram_used")
    r.facts.append(f"card: {name} at {card.pci}" + (f", {total:.1f} GiB, {total - used:.1f} GiB free" if total and used is not None else ""))
    if card.device_id != R9700:
        r.warnings.append("only the Radeon AI PRO R9700 has been tested")
    if total and used is not None:
        need = CARD_BASE_GIB + CARD_SPARE_GIB + kv_tokens * KV_BYTES_PER_TOKEN / GIB
        hot = total - used - need
        if hot < HOT_MIN_GIB:
            r.problems.append(f"{total - used:.1f} GiB free on the card, {need + HOT_MIN_GIB:.1f} GiB needed for {kv_tokens:,} tokens of "
                              "context: end the other programs on the card or choose a smaller context")
        elif hot < hot_gib - 0.5:
            r.warnings.append(f"room for about {hot:.0f} instead of {hot_gib:.0f} GiB of often used experts: a little slower")
    else:
        r.warnings.append("the driver does not say how much memory the card has")

    link = slowest_link(card.dev)
    if link:
        r.link = link_name(link)
        if link[0] < TESTED_LINK[0]:        # the driver slows an idle link down: only the lanes say something now
            r.facts.append(f"link: {link[1]} lanes, idling at PCIe {PCIE_GEN.get(link[0], '?')}; the server looks again while it loads the model")
        else:
            r.facts.append(f"link: {r.link}, about {bandwidth(link):.1f} GB/s per direction before overhead")
        if link[1] < TESTED_LINK[1]:
            r.warnings.append(slow_link(link))
    else:
        r.warnings.append("the speed of the link to the card cannot be read")

    gtt = _gib(igpu.dev / "mem_info_gtt_total")
    avail = next((int(ln.split()[1]) / 1024**2 for ln in _read(root / "proc/meminfo").splitlines() if ln.startswith("MemAvailable:")), None)
    r.facts.append("Strix Halo: " + ", ".join(x for x in (
        f"{avail:.0f} GiB of memory available" if avail is not None else "",
        f"its GPU may use up to {gtt:.0f} GiB" if gtt is not None else "") if x))
    # Not a problem: Strix Halo alone needs even more, so falling back would not help.
    if avail is not None and avail < EXPERTS_GIB:
        r.warnings.append(f"about {EXPERTS_GIB:.0f} GiB of memory are needed for the experts, {avail:.0f} GiB are available")
    if gtt is not None and gtt < EXPERTS_GIB:
        r.warnings.append(f"the GPU of Strix Halo may use only {gtt:.0f} GiB: raise ttm.pages_limit (see the guide)")

    kernel = _read(root / "proc/sys/kernel/osrelease") or platform.release()
    dkms = _read(root / "sys/module/amdgpu/version")
    r.facts.append(f"driver: Linux {kernel}, amdgpu " + (dkms if dkms else "of the kernel"))
    if dkms or not kernel.startswith(TESTED_KERNEL + "."):
        r.warnings.append(f"tested with Linux {TESTED_KERNEL} and the amdgpu driver of the kernel")
    if route_file and not Path(route_file).is_file():
        r.warnings.append(f"{route_file} is missing: the model's own preference picks the experts on the card, which was not measured")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description="Check a Strix Halo machine with a Radeon AI PRO R9700 (reads sysfs only)")
    ap.add_argument("--context", type=int, default=int(os.environ.get("TOBU_NEMO_KV_POOL_TOKENS") or 393216), help="tokens of all users together [393216]")
    ap.add_argument("--hot-gb", type=float, default=float(os.environ.get("TOBU_NEMO_SPLIT_HOT_EXPERTS_GB") or 12), help="GiB of often used experts on the card [12]")
    a = ap.parse_args()
    r = check(a.context, a.hot_gb)
    print("\n".join(r.lines()))
    print("result: " + ("the server will use the card" if r.ok else "the server will run on Strix Halo alone"))
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
