"""Thread-safe IPC wrapper & multi-entry LRU Prefix Cache for tobu-nemochonk."""
from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator


class ClientDisconnectedError(Exception):
    """Raised when the HTTP client closes its connection while queued, prefilling, or decoding."""


def _f2i(f: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(f)))[0]


@dataclass
class PrefixEntry:
    slot_id: int
    tokens: list[int]
    nbytes: int
    kind: str  # "system", "prompt", "turn"
    last_used: float


@dataclass
class SyncStats:
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    hit_type: str  # "live" | "snapshot" | "miss"
    load_ms: float
    prefill_ms: float


class NemoEngineClient:
    """Owns the tobu-nemochonk IPC subprocess and multi-entry LRU GDP/Conv/KV prefix cache."""

    def __init__(
        self,
        bin_path: str,
        model_path: str,
        context_length: int = 262144,
        batch_size: int = 4096,
        draft_depth: int = 3,
        fast_mode: bool = False,
        bf16_nonexp: bool = False,
        use_docker: bool = True,
        docker_image: str = "tobu-build:gfx1151",
        cache_max_gb: float = 20.0,
        mmproj_path: str | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        self.bin_path = str(Path(bin_path).resolve())
        self.model_path = str(Path(model_path).resolve())
        self.mmproj_path = str(Path(mmproj_path).resolve()) if mmproj_path else None
        self.context_length = context_length
        self.batch_size = batch_size
        self.draft_depth = draft_depth
        self.fast_mode = fast_mode
        self.bf16_nonexp = bf16_nonexp
        self.use_docker = use_docker
        self.docker_image = docker_image
        self.cache_max_bytes = int(cache_max_gb * (1024**3))
        self.extra_env = dict(extra_env or {})

        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.vocab_size = 262144
        self.max_ctx = context_length
        self.has_mtp = True
        self.has_vision = False
        self.eos_id = 2

        # Live GPU state tracking
        self._live_tokens: list[int] = []

        # Multi-entry LRU snapshot prefix cache (host RAM managed inside tobu-nemochonk)
        self._next_slot = 1
        self._slots: OrderedDict[int, PrefixEntry] = OrderedDict()
        self._cache_bytes = 0

        # Telemetry
        self.stats = {
            "requests": 0,
            "cache_hits_live": 0,
            "cache_hits_snapshot": 0,
            "cache_misses": 0,
            "total_prompt_tokens": 0,
            "total_cached_tokens": 0,
            "total_prefill_tokens": 0,
            "total_gen_tokens": 0,
            "total_mtp_drafted": 0,
            "total_mtp_accepted": 0,
        }

    def start(self):
        inner = [
            self.bin_path,
            "--model", self.model_path,
            "--context", str(self.context_length),
            "--batch", str(self.batch_size),
            "--draft", str(self.draft_depth),
        ]
        if self.fast_mode:
            inner.append("--fast")
        if self.bf16_nonexp:
            inner.append("--bf16-nonexp")
        if self.mmproj_path:
            inner.extend(["--mmproj", self.mmproj_path])

        if self.use_docker:
            vgid = os.popen("getent group video | cut -d: -f3").read().strip()
            rgid = os.popen("getent group render | cut -d: -f3").read().strip()
            # Mount parent directories of binary, model, and mmproj cleanly (host-independent!)
            mounts: dict[str, str] = {}
            mount_list = [(Path(self.bin_path).parent, False), (Path(self.model_path).parent, True)]
            if self.mmproj_path:
                mount_list.append((Path(self.mmproj_path).parent, True))
            for p, ro in mount_list:
                s = str(p)
                if s not in mounts:
                    mounts[s] = ":ro" if ro else ""
            cmd = [
                "docker", "run", "--rm", "-i", "--network", "none",
                "--device", "/dev/kfd", "--device", "/dev/dri",
                "--ulimit", "memlock=-1", "--security-opt", "seccomp=unconfined", "--ipc=host",
                "-u", f"{os.getuid()}:{os.getgid()}",
                "-e", "HOME=/tmp",
                "-e", "LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-10.1/lib",
            ]
            dlabel = os.environ.get("TOBU_DOCKER_LABEL", "").strip()
            if dlabel:
                cmd.extend(["--label", dlabel])
            if vgid:
                cmd.extend(["--group-add", vgid])
            if rgid:
                cmd.extend(["--group-add", rgid])
            for mdir, mode in mounts.items():
                cmd.extend(["-v", f"{mdir}:{mdir}{mode}"])
            for k, v in self.extra_env.items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.append(self.docker_image)
            cmd.extend(inner)
            env = None
        else:
            cmd = inner
            env = dict(os.environ)
            env.update(self.extra_env)

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            env=env,
        )
        st, body = self._call(0)
        if st != 0 or len(body) < 36:
            raise RuntimeError(f"tobu-nemochonk INFO failed: status={st}")
        vals = struct.unpack("<9i", body[:36])
        self.vocab_size = vals[0]
        self.max_ctx = vals[1]
        self.has_mtp = bool(vals[2])
        self.eos_id = vals[3]
        self._live_tokens = []
        # Query optional vision capability (cmd 15, backward-compatible if older engine returns -2)
        vst, vbody = self._call(15)
        self.has_vision = (vst == 0 and len(vbody) >= 16 and struct.unpack("<4i", vbody[:16])[0] == 1)

    def encode_image_locked(self, raw_bytes: bytes) -> tuple[int, int] | None:
        """Encode image bytes on GPU (or hit content-addressed cache); returns (img_id, n_vis) or None."""
        if not self.has_vision or not raw_bytes:
            return None
        digest = hashlib.sha256(raw_bytes).digest()
        h0, h1, h2, h3 = struct.unpack("<4I", digest[:16])
        nbytes = len(raw_bytes)
        pad = (-nbytes) & 3
        padded = raw_bytes + (b"\x00" * pad)
        n_words = len(padded) // 4
        # Send header + raw bytes directly without unpacking millions of Python ints!
        assert self.proc is not None and self.proc.stdin is not None
        hdr = struct.pack("<ii5I", 16, 5 + n_words, h0, h1, h2, h3, nbytes)
        self.proc.stdin.write(hdr + padded)
        self.proc.stdin.flush()
        status, n = struct.unpack("<ii", self._read_exact(8))
        body = self._read_exact(4 * n) if n > 0 else b""
        if status != 0 or len(body) < 16:
            return None
        img_id, n_vis, _w, _h = struct.unpack("<4i", body[:16])
        return (img_id, n_vis) if n_vis > 0 else None

    def stop(self):
        p = self.proc
        self.proc = None
        if p is None:
            return
        try:
            if p.stdin:
                p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=10)
        except Exception:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()

    def _read_exact(self, n: int) -> bytes:
        assert self.proc is not None and self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            ch = self.proc.stdout.read(n - len(buf))
            if not ch:
                raise RuntimeError(f"tobu-nemochonk IPC EOF ({len(buf)}/{n})")
            buf.extend(ch)
        return bytes(buf)

    def _call(self, cmd_id: int, ints: list[int] | None = None) -> tuple[int, bytes]:
        assert self.proc is not None and self.proc.stdin is not None
        data = ints or []
        hdr = struct.pack("<ii", cmd_id, len(data))
        payload = struct.pack(f"<{len(data)}i", *data) if data else b""
        self.proc.stdin.write(hdr + payload)
        self.proc.stdin.flush()
        status, n = struct.unpack("<ii", self._read_exact(8))
        body = self._read_exact(4 * n) if n > 0 else b""
        return status, body

    def _ipc_reset(self):
        st, _ = self._call(1)
        if st != 0:
            raise RuntimeError(f"RESET failed: {st}")
        self._live_tokens = []

    def _ipc_sync(self, ids: list[int]) -> float:
        st, body = self._call(2, ids)
        if st != 0:
            raise RuntimeError(f"SYNC failed: {st} (len={len(ids)})")
        pos, us = struct.unpack("<ii", body[:8])
        self._live_tokens = list(ids)
        return us / 1000.0

    def _ipc_save(self, slot_id: int) -> int:
        st, body = self._call(6, [slot_id])
        if st != 0:
            raise RuntimeError(f"SAVE({slot_id}) failed: {st}")
        lo, hi = struct.unpack("<II", body[:8])
        return lo | (hi << 32)

    def _ipc_load(self, slot_id: int):
        st, _ = self._call(7, [slot_id])
        if st != 0:
            raise RuntimeError(f"LOAD({slot_id}) failed: {st}")

    def _ipc_drop(self, slot_id: int):
        self._call(8, [slot_id])

    def _save_snapshot_locked(self, kind: str) -> None:
        if self.cache_max_bytes <= 0 or len(self._live_tokens) < 128:
            return
        # Deduplicate: skip if an identical token sequence is already snapshotted
        for entry in self._slots.values():
            if len(entry.tokens) == len(self._live_tokens) and entry.tokens == self._live_tokens:
                entry.last_used = time.time()
                self._slots.move_to_end(entry.slot_id)
                return

        slot_id = self._next_slot
        self._next_slot += 1
        nbytes = self._ipc_save(slot_id)
        entry = PrefixEntry(
            slot_id=slot_id,
            tokens=list(self._live_tokens),
            nbytes=nbytes,
            kind=kind,
            last_used=time.time(),
        )
        self._slots[slot_id] = entry
        self._cache_bytes += nbytes
        self._evict_locked(keep_slot=slot_id)

    def _evict_locked(self, keep_slot: int = -1):
        # Evict oldest non-system entries first, then oldest system entries, until within budget
        while self._cache_bytes > self.cache_max_bytes and len(self._slots) > 1:
            victim_id = None
            for sid, e in self._slots.items():
                if sid != keep_slot and e.kind != "system":
                    victim_id = sid
                    break
            if victim_id is None:
                for sid in self._slots:
                    if sid != keep_slot:
                        victim_id = sid
                        break
            if victim_id is None:
                break
            e = self._slots.pop(victim_id)
            self._cache_bytes -= e.nbytes
            self._ipc_drop(victim_id)

    def prepare_prompt_locked(
        self,
        prompt_ids: list[int],
        system_prefix_len: int = 0,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> SyncStats:
        """Restore longest matching live or snapshot prefix and prefill only the unseen suffix."""
        if len(prompt_ids) >= self.max_ctx:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_context {self.max_ctx}")

        if cancel_cb and cancel_cb():
            raise ClientDisconnectedError("client disconnected before prefill")

        n = len(prompt_ids)
        # 1) Can we reuse live GPU state directly (0.00 ms)? Only if live_tokens is an exact prefix of prompt_ids!
        live_len = 0
        if self._live_tokens and len(self._live_tokens) <= n:
            if prompt_ids[: len(self._live_tokens)] == self._live_tokens:
                live_len = len(self._live_tokens)

        # 2) Find longest saved snapshot that is an exact prefix of prompt_ids
        best_snap: PrefixEntry | None = None
        best_snap_len = 0
        for entry in self._slots.values():
            el = len(entry.tokens)
            if el > best_snap_len and el <= n and prompt_ids[:el] == entry.tokens:
                best_snap = entry
                best_snap_len = el

        load_ms = 0.0
        if live_len > 0 and live_len >= best_snap_len:
            hit_type = "live"
            cached = live_len
            self.stats["cache_hits_live"] += 1
        elif best_snap is not None and best_snap_len > 0:
            hit_type = "snapshot"
            cached = best_snap_len
            t0 = time.perf_counter()
            self._ipc_load(best_snap.slot_id)
            load_ms = (time.perf_counter() - t0) * 1000.0
            self._live_tokens = list(best_snap.tokens)
            best_snap.last_used = time.time()
            self._slots.move_to_end(best_snap.slot_id)
            self.stats["cache_hits_snapshot"] += 1
        else:
            hit_type = "miss"
            cached = 0
            self._ipc_reset()
            self.stats["cache_misses"] += 1

        if progress_cb:
            progress_cb(cached, n)

        def _sync_chunked(target_len: int) -> float:
            step = max(4096, self.batch_size * 2)
            ms = 0.0
            while len(self._live_tokens) < target_len or (len(self._live_tokens) == 0 and target_len > 0):
                if cancel_cb and cancel_cb():
                    raise ClientDisconnectedError("client disconnected during prefill")
                cur = len(self._live_tokens)
                nxt = min(target_len, cur + step)
                ms += self._ipc_sync(prompt_ids[:nxt])
                if progress_cb:
                    progress_cb(nxt, n)
            return ms

        prefill_ms = 0.0
        # 3) If system+tools preamble is larger than cached prefix and smaller than full prompt, snapshot it!
        if system_prefix_len >= 128 and system_prefix_len > cached and system_prefix_len < n - 32:
            prefill_ms += _sync_chunked(system_prefix_len)
            self._save_snapshot_locked("system")

        # 4) Sync remaining prompt suffix
        if len(self._live_tokens) < n or hit_type == "miss":
            prefill_ms += _sync_chunked(n)

        # 5) Snapshot post-prompt state (guarantees 100% hit on next turn even if client strips reasoning_content!)
        self._save_snapshot_locked("prompt")

        prefill_tokens = n - cached
        self.stats["requests"] += 1
        self.stats["total_prompt_tokens"] += n
        self.stats["total_cached_tokens"] += cached
        self.stats["total_prefill_tokens"] += prefill_tokens
        return SyncStats(
            prompt_tokens=n,
            cached_tokens=cached,
            prefill_tokens=prefill_tokens,
            hit_type=hit_type,
            load_ms=load_ms,
            prefill_ms=prefill_ms,
        )

    def stream_cycles_locked(
        self,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        top_k: int = 0,
        seed: int = 0,
        draft_depth: int = -1,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_penalty: float = 1.0,
        repeat_last_n: int = 64,
    ) -> Iterator[tuple[list[int], bool, dict]]:
        """Yield (cycle_tokens, stopped, cycle_meta) one MTP cycle at a time for real-time SSE."""
        generated = 0
        first = True
        while generated < max_tokens:
            rem = max_tokens - generated
            req = [
                rem,
                draft_depth,
                _f2i(temperature),
                _f2i(top_p),
                _f2i(min_p),
                int(top_k),
                int(seed) & 0x7FFFFFFF,
                1 if first else 0,
                _f2i(presence_penalty),
                _f2i(frequency_penalty),
                _f2i(repeat_penalty),
                int(repeat_last_n),
            ]
            first = False
            st, body = self._call(12, req)
            if st != 0:
                raise RuntimeError(f"STEP_CYCLE failed: {st}")
            arr = struct.unpack(f"<{len(body)//4}i", body)
            stopped = bool(arr[0])
            cnt = arr[1]
            toks = list(arr[2 : 2 + cnt])
            cyc = arr[2 + cnt]
            drafted = arr[2 + cnt + 1]
            accepted = arr[2 + cnt + 2]
            elapsed_us = arr[2 + cnt + 3]

            # Update our mirror of live GPU tokens (engine pushes all committed tokens except a standalone first_tok==eos)
            if toks:
                if stopped and len(toks) == 1 and toks[0] == self.eos_id:
                    pass  # first_tok == eos is not appended to engine tokens_
                else:
                    self._live_tokens.extend(toks)

            generated += len(toks)
            self.stats["total_gen_tokens"] += len(toks)
            self.stats["total_mtp_drafted"] += drafted
            self.stats["total_mtp_accepted"] += accepted

            yield toks, stopped, {
                "cycles": cyc,
                "drafted": drafted,
                "accepted": accepted,
                "elapsed_us": elapsed_us,
            }
            if stopped or cnt == 0:
                break

    def finish_turn_locked(self):
        """Snapshot post-generation state (guarantees 100% live/snap hit if client keeps reasoning_content)."""
        self._save_snapshot_locked("turn")

    def telemetry(self) -> dict:
        pt = self.stats["total_prompt_tokens"]
        ct = self.stats["total_cached_tokens"]
        dr = self.stats["total_mtp_drafted"]
        ac = self.stats["total_mtp_accepted"]
        return {
            **self.stats,
            "cache_hit_token_pct": round(100.0 * ct / pt, 2) if pt else 0.0,
            "mtp_accept_pct": round(100.0 * ac / dr, 2) if dr else 0.0,
            "cache_entries": len(self._slots),
            "cache_bytes": self._cache_bytes,
            "cache_mb": round(self._cache_bytes / (1024 * 1024), 1),
            "cache_max_mb": round(self.cache_max_bytes / (1024 * 1024), 1),
            "live_pos": len(self._live_tokens),
        }
