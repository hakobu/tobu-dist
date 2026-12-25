"""Multi-slot continuous-batching IPC engine client, shared paged KV pool scheduler,
and RAM + SSD persistent prefix cache for tobu-mistral5-nano.
"""
from __future__ import annotations

import hashlib
import os
import queue
import select
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator


class ClientDisconnectedError(Exception):
    """Raised when the HTTP client closes its connection while queued, prefilling, or decoding."""


class EngineDiedError(RuntimeError):
    """The engine process is gone or has given up (a GPU did not answer). Nothing works any more until the server restarts."""


def _f2i(f: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(f)))[0]


def _pack_path_words(path_str: str) -> tuple[int, list[int]]:
    raw = path_str.encode("utf-8")
    pad = (-len(raw)) & 3
    padded = raw + (b"\x00" * pad)
    n_words = len(padded) // 4
    words = list(struct.unpack(f"<{n_words}i", padded)) if n_words else []
    return len(raw), words


def _first_picture(tokens: list[int]) -> int:
    return next(i for i, t in enumerate(tokens) if t < 0) if tokens and min(tokens) < 0 else 0


@dataclass
class PrefixEntry:
    snap_id: int
    tokens: list[int]
    tok_hash: str
    nbytes: int
    kind: str  # "system", "prompt", "turn"
    last_used: float
    disk_path: str = ""
    pictures: int = 0        # place of the first picture row; 0 = none (a prompt starts with a text token)

    def __post_init__(self):
        self.pictures = _first_picture(self.tokens)


@dataclass
class DiskPrefixEntry:
    path: str
    tokens: list[int]
    tok_hash: str
    nbytes: int
    mtime: float
    pictures: int = 0        # place of the first picture row; 0 = none (a prompt starts with a text token)

    def __post_init__(self):
        self.pictures = _first_picture(self.tokens)


@dataclass
class SyncStats:
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    hit_type: str  # "live" | "ram" | "disk" | "miss"
    load_ms: float
    prefill_ms: float


@dataclass
class _SlotJob:
    job_id: str
    prompt_ids: list[int]
    system_prefix_len: int
    sample_params: dict[str, Any]
    max_tokens: int
    priority_rank: int  # 0 = highest (judge), 4 = lowest (background)
    progress_cb: Callable[[int, int], None] | None
    cancel_cb: Callable[[], bool] | None
    enqueue_t: float = field(default_factory=time.perf_counter)
    event_q: queue.Queue = field(default_factory=queue.Queue)
    stop_ev: threading.Event = field(default_factory=threading.Event)
    # Runtime scheduler state
    slot_id: int = -1
    state: str = "waiting_kv"  # "waiting_kv" | "prefill" | "decode" | "done"
    cur_pos: int = 0
    cached_tokens: int = 0
    hit_type: str = "miss"
    load_ms: float = 0.0
    prefill_ms: float = 0.0
    sys_snap_done: bool = False
    generated: int = 0
    first_step: bool = True
    paused_kv: bool = False
    aborted: bool = False
    sync_sent: bool = False
    live_tokens: list[int] = field(default_factory=list)
    pictures: dict[int, tuple[bytes, bytes]] = field(default_factory=dict)  # number in prompt_ids -> content hash, file; until all is read


class RequestHandle:
    """Consumer handle returned by submit_request(); safe to consume from an HTTP handler thread."""

    def __init__(self, job: _SlotJob, wake_cb: Callable[[], None]):
        self._job = job
        self._wake_cb = wake_cb
        self._sync_stats: SyncStats | None = None

    def cancel(self):
        self._job.stop_ev.set()
        self._wake_cb()

    def wait_sync(self) -> SyncStats:
        if self._sync_stats is not None:
            return self._sync_stats
        while True:
            try:
                ev = self._job.event_q.get(timeout=0.15)
            except queue.Empty:
                if self._job.cancel_cb and self._job.cancel_cb():
                    self.cancel()
                    raise ClientDisconnectedError("client disconnected while waiting for prefill")
                continue
            kind = ev[0]
            if kind == "sync":
                self._sync_stats = ev[1]
                return self._sync_stats
            if kind == "error":
                raise ev[1]
            if kind == "done":
                raise ClientDisconnectedError("job ended before sync completed")

    def iter_cycles(self) -> Iterator[tuple[list[int], bool, dict[str, Any]]]:
        while True:
            try:
                ev = self._job.event_q.get(timeout=0.15)
            except queue.Empty:
                if self._job.cancel_cb and self._job.cancel_cb():
                    self.cancel()
                    raise ClientDisconnectedError("client disconnected during decode")
                continue
            kind = ev[0]
            if kind == "tokens":
                _, toks, stopped, meta = ev
                yield toks, stopped, meta
                if stopped:
                    return
            elif kind == "error":
                raise ev[1]
            elif kind == "done":
                return


class NemoEngineClient:
    """Owns the tobu-mistral5-nano IPC subprocess, continuous-batching scheduler,
    shared paged KV pool admission, and RAM + SSD prefix snapshot cache.
    """

    DISK_HDR_FMT = "<8sQiI8Q"
    DISK_HDR_SIZE = struct.calcsize(DISK_HDR_FMT)  # 88 bytes
    DISK_MAGIC = b"NEMOSNP1"

    def __init__(
        self,
        bin_path: str,
        model_path: str,
        context_length: int = 524288,
        batch_size: int = 4096,
        draft_depth: int = 3,
        num_slots: int = 4,
        kv_pool_tokens: int = 0,
        fast_mode: bool = False,
        bf16_nonexp: bool = False,
        use_docker: bool = True,
        docker_image: str = "tobu-build:gfx1151",
        cache_max_gb: float = 20.0,
        disk_dir: str | None = None,
        disk_max_gb: float = 40.0,
        mmproj_path: str | None = None,
        extra_env: dict[str, str] | None = None,
        drop_env: tuple[str, ...] = (),
        batch_spec: bool = False,
        call_limit_s: float | None = None,
    ):
        self.bin_path = str(Path(bin_path).resolve())
        self.model_path = str(Path(model_path).resolve())
        self.mmproj_path = str(Path(mmproj_path).resolve()) if mmproj_path else None
        self.context_length = int(context_length)
        self.batch_size = int(batch_size)
        self.draft_depth = int(draft_depth)
        self.num_slots = max(1, min(8, int(num_slots)))
        self.kv_pool_tokens = max(0, int(kv_pool_tokens))
        self.fast_mode = bool(fast_mode)
        self.bf16_nonexp = bool(bf16_nonexp)
        self.use_docker = bool(use_docker)
        self.docker_image = docker_image
        self.cache_max_bytes = int(cache_max_gb * (1024**3))
        dd = disk_dir or os.environ.get("TOBU_NEMO_DISK_DIR") or os.environ.get("TOBU_FNX_DISK_DIR") or ""
        self.disk_dir = str(Path(dd).expanduser().resolve()) if dd.strip() else ""
        self.disk_max_bytes = int(disk_max_gb * (1024**3))
        self.extra_env = dict(extra_env or {})
        self.drop_env = tuple(drop_env)             # settings of this shell the engine must not see (--no-docker)
        self.batch_spec = bool(batch_spec)          # draft for several users in one step
        self.call_limit_s = call_limit_s            # longest wait for one answer of the engine; None: as long as it takes
        self.fatal = ""                             # why the engine is lost; no request is served after that

        self.lock = threading.Lock()  # protects queue/state metadata + legacy sync callers
        self.proc: subprocess.Popen | None = None
        self.vocab_size = 262144
        self.max_ctx = self.context_length
        self.has_mtp = True
        self.has_vision = False
        self.eos_id = 2
        self.state_hash = 0
        self.card: dict[str, Any] = {}              # second GPU, see _ipc_card_info

        # Paged KV pool metadata (populated from POOL_INFO cmd 21)
        self.pool_total_pages = 0
        self.pool_used_pages = 0
        self.pool_free_pages = 0
        self.pool_page_size = 256
        self.kv_bytes_per_tok = 11520

        # Multi-entry LRU RAM snapshot cache + SSD persistent prefix index
        self._next_snap_id = 1
        self._ram_snaps: OrderedDict[int, PrefixEntry] = OrderedDict()
        self._ram_bytes = 0
        self._disk_snaps: OrderedDict[str, DiskPrefixEntry] = OrderedDict()  # tok_hash -> DiskPrefixEntry
        self._disk_bytes = 0

        # Continuous-batching scheduler state
        self._sched_cond = threading.Condition()
        self._sched_thread: threading.Thread | None = None
        self._running = False
        self._waiting_jobs: list[_SlotJob] = []
        self._active_slots: dict[int, _SlotJob] = {}  # hw_slot_id -> _SlotJob
        self._free_slot_ids: list[int] = list(range(self.num_slots))
        self._img_reqs: list[tuple[bytes, list[Any], threading.Event]] = []
        self._img_digest: dict[int, bytes] = {}     # picture number of this engine run -> hash of its content and of the encoder
        self._img_live: OrderedDict[int, bytes] = OrderedDict()     # the pictures the engine still has, as in EncodeOrGetImage -> content
        self._brought = threading.local()           # .pictures: what this HTTP thread has encoded for the request it will submit
        self._pic_norm: tuple[list[int], bytes, list[tuple[int, int]]] = ([], b"", [])      # the last prompt with pictures, see _pic_hash
        self._prefill_rr = 0
        self._active_slot_hw = 0

        # Legacy single-slot mirror (kept for direct callers)
        self._live_tokens: list[int] = []

        # Telemetry
        self.stats = {
            "requests": 0,
            "cache_hits_live": 0,
            "cache_hits_snapshot": 0,
            "cache_hits_disk": 0,
            "cache_misses": 0,
            "total_prompt_tokens": 0,
            "total_cached_tokens": 0,
            "total_prefill_tokens": 0,
            "total_gen_tokens": 0,
            "total_mtp_drafted": 0,
            "total_mtp_accepted": 0,
            "batched_steps": 0,
            "solo_cycles": 0,
            "kv_pool_waits": 0,
            "pictures_again": 0,
        }

    def alive(self) -> bool:
        p = self.proc
        return p is not None and p.poll() is None and not self.fatal

    def start(self):
        if self.disk_dir:
            Path(self.disk_dir).mkdir(parents=True, exist_ok=True)

        inner = [
            self.bin_path,
            "--model", self.model_path,
            "--context", str(self.context_length),
            "--slots", str(self.num_slots),
            "--batch", str(self.batch_size),
            "--draft", str(self.draft_depth),
        ]
        if self.kv_pool_tokens > 0:
            inner.extend(["--kv-pool-tokens", str(self.kv_pool_tokens)])
        if self.fast_mode:
            inner.append("--fast")
        if self.bf16_nonexp:
            inner.append("--bf16-nonexp")
        if self.mmproj_path:
            inner.extend(["--mmproj", self.mmproj_path])

        if self.use_docker:
            vgid = os.popen("getent group video | cut -d: -f3").read().strip()
            rgid = os.popen("getent group render | cut -d: -f3").read().strip()
            mounts: dict[str, str] = {}
            mount_list: list[tuple[Path, bool]] = [
                (Path(self.bin_path).parent, False),
                (Path(self.model_path).parent, True),
            ]
            if self.mmproj_path:
                mount_list.append((Path(self.mmproj_path).parent, True))
            if self.disk_dir:
                mount_list.append((Path(self.disk_dir), False))
            if self.extra_env.get("TOBU_NEMO_SPLIT_ROUTE_FILE"):
                mount_list.append((Path(self.extra_env["TOBU_NEMO_SPLIT_ROUTE_FILE"]).parent, True))
            if self.extra_env.get("TOBU_NEMO_SPLIT_ROUTE_SAVE"):
                mount_list.append((Path(self.extra_env["TOBU_NEMO_SPLIT_ROUTE_SAVE"]).parent, False))
            for p, ro in mount_list:
                s = str(p)
                # Prefer rw if same directory appears both ro and rw
                if s not in mounts or (mounts[s] == ":ro" and not ro):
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
            env = {k: v for k, v in os.environ.items() if k not in self.drop_env}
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
            raise RuntimeError(f"tobu-mistral5-nano INFO failed: status={st}")
        vals = struct.unpack("<9i", body[:36])
        self.vocab_size = vals[0]
        self.max_ctx = vals[1]
        self.has_mtp = bool(vals[2])
        self.eos_id = vals[3]
        self._live_tokens = []

        # Query vision capability (cmd 15)
        vst, vbody = self._call(15)
        self.has_vision = (vst == 0 and len(vbody) >= 16 and struct.unpack("<4i", vbody[:16])[0] == 1)

        # Query paged KV pool & model state hash (cmd 21)
        pst, pbody = self._call(21)
        if pst == 0 and len(pbody) >= 36:
            pv = struct.unpack("<7i2I", pbody[:36])
            self.num_slots = pv[0]
            self.max_ctx = pv[1]
            self.pool_total_pages = pv[2]
            self.pool_used_pages = pv[3]
            self.pool_free_pages = pv[4]
            self.pool_page_size = max(1, pv[5])
            self.kv_bytes_per_tok = pv[6]
            self.state_hash = pv[7] | (pv[8] << 32)
        self._free_slot_ids = list(range(self.num_slots))
        self.card = self._ipc_card_info()

        # Index existing SSD prefix cache files (header-only scan, <5 ms!)
        if self.disk_dir:
            self._scan_disk_cache()

        self._running = True
        self._sched_thread = threading.Thread(target=self._sched_main, name="nemo-sched", daemon=True)
        self._sched_thread.start()

    def stop(self):
        with self._sched_cond:
            self._running = False
            self._sched_cond.notify_all()
        th = self._sched_thread
        if th is not None:
            th.join(timeout=15.0)
            self._sched_thread = None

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
            p.wait(timeout=1 if self.fatal else 10)
        except Exception:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()

    # -------------------- Low-level IPC (scheduler thread only once running) --------------------

    def _read_exact(self, n: int) -> bytes:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()              # not through the buffered reader: poll() would not see its buffer
        poll = None
        if self.call_limit_s is not None:
            poll = select.poll()
            poll.register(fd, select.POLLIN)
        buf = bytearray()
        while len(buf) < n:
            if poll is not None and not poll.poll(self.call_limit_s * 1000):
                raise TimeoutError(f"no answer for {self.call_limit_s:g} s")
            ch = os.read(fd, n - len(buf))
            if not ch:
                raise EOFError(f"tobu-mistral5-nano IPC EOF ({len(buf)}/{n})")
            buf.extend(ch)
        return bytes(buf)

    def _call(self, cmd_id: int, ints: list[int] | None = None) -> tuple[int, bytes]:
        """One request, one reply. Status -4, a broken pipe or silence is the end of the engine, not of one request."""
        if self.fatal:
            raise EngineDiedError(self.fatal)
        assert self.proc is not None and self.proc.stdin is not None
        data = ints or []
        try:
            self.proc.stdin.write(struct.pack(f"<{len(data) + 2}i", cmd_id, len(data), *data))
            self.proc.stdin.flush()
            status, n = struct.unpack("<ii", self._read_exact(8))
            body = self._read_exact(4 * n) if n > 0 else b""
        except (OSError, EOFError) as ex:
            self.fatal = f"engine process lost ({ex})"
            raise EngineDiedError(self.fatal) from ex
        if status == -4:
            self.fatal = "one of the two GPUs did not answer for 5 s"
            raise EngineDiedError(self.fatal)
        return status, body

    def _ipc_card_info(self) -> dict[str, Any]:
        """What the engine keeps on a second GPU; {} without one."""
        st, body = self._call(32)
        if st != 0 or len(body) < 24:
            return {}
        hot_mb, per_layer, free_mb, total_mb, _target, on = struct.unpack("<6i", body[:24])
        if not on:
            return {}
        return {"hot_experts_gib": round(hot_mb / 1024, 2), "hot_experts_per_layer": per_layer,
                "memory_free_gib": round(free_mb / 1024, 2), "memory_total_gib": round(total_mb / 1024, 2)}

    def _ipc_select_slot(self, slot_id: int) -> tuple[int, int, int, int]:
        st, body = self._call(20, [slot_id])
        if st != 0 or len(body) < 16:
            raise RuntimeError(f"SELECT_SLOT({slot_id}) failed: {st}")
        pos, used_p, free_p, tot_p = struct.unpack("<4i", body[:16])
        self._active_slot_hw = slot_id
        self.pool_free_pages = free_p
        self.pool_total_pages = tot_p
        self.pool_used_pages = tot_p - free_p
        return pos, used_p, free_p, tot_p

    def _ipc_reset_slot(self, slot_id: int):
        self._ipc_select_slot(slot_id)
        st, _ = self._call(1)
        if st != 0:
            raise RuntimeError(f"RESET(slot={slot_id}) failed: {st}")
        self._refresh_pool_info()

    def _refresh_pool_info(self):
        pst, pbody = self._call(21)
        if pst == 0 and len(pbody) >= 28:
            pv = struct.unpack("<7i", pbody[:28])
            self.pool_total_pages = pv[2]
            self.pool_used_pages = pv[3]
            self.pool_free_pages = pv[4]

    def _ipc_append_chunk(self, slot_id: int, ids: list[int], compute_logits: bool) -> tuple[int, int, float]:
        """Returns (rc, new_pos, elapsed_ms). rc == -3 means POOL_FULL."""
        st, body = self._call(22, [slot_id, 1 if compute_logits else 0, *ids])
        if st == -3:
            return -3, 0, 0.0
        if st != 0 or len(body) < 16:
            raise RuntimeError(f"APPEND_CHUNK(slot={slot_id}, n={len(ids)}) failed: {st}")
        pos, us, _used_p, free_p = struct.unpack("<4i", body[:16])
        self._active_slot_hw = slot_id
        self.pool_free_pages = free_p
        self.pool_used_pages = max(0, self.pool_total_pages - free_p)
        return 0, pos, us / 1000.0

    def _ipc_step_cycle(self, slot_id: int, max_left: int, sp: dict[str, Any], first: bool) -> tuple[int, bool, list[int], dict[str, Any]]:
        self._ipc_select_slot(slot_id)
        req = [
            max_left,
            int(sp.get("draft_depth", -1)),
            _f2i(sp.get("temperature", 1.0)),
            _f2i(sp.get("top_p", 1.0)),
            _f2i(sp.get("min_p", 0.005)),
            int(sp.get("top_k", 0)),
            int(sp.get("seed", 0)) & 0x7FFFFFFF,
            1 if first else 0,
            _f2i(sp.get("presence_penalty", 0.0)),
            _f2i(sp.get("frequency_penalty", 0.0)),
            _f2i(sp.get("repeat_penalty", 1.0)),
            int(sp.get("repeat_last_n", 64)),
        ]
        st, body = self._call(12, req)
        if st == -3:
            return -3, False, [], {}
        if st != 0:
            raise RuntimeError(f"STEP_CYCLE(slot={slot_id}) failed: {st}")
        arr = struct.unpack(f"<{len(body)//4}i", body)
        stopped = bool(arr[0])
        cnt = arr[1]
        toks = list(arr[2 : 2 + cnt])
        meta = {
            "cycles": arr[2 + cnt],
            "drafted": arr[2 + cnt + 1],
            "accepted": arr[2 + cnt + 2],
            "elapsed_us": arr[2 + cnt + 3],
        }
        return 0, stopped, toks, meta

    def _ipc_step_batch(self, jobs: list[_SlotJob]) -> tuple[list[tuple[int, bool, int]], int]:
        k = len(jobs)
        payload = [k]
        for j in jobs:
            sp = j.sample_params
            rem = max(1, j.max_tokens - j.generated)
            payload.extend([
                j.slot_id,
                rem,
                _f2i(sp.get("temperature", 1.0)),
                _f2i(sp.get("top_p", 1.0)),
                _f2i(sp.get("min_p", 0.005)),
                int(sp.get("top_k", 0)),
                int(sp.get("seed", 0)) & 0x7FFFFFFF,
                1 if j.first_step else 0,
                _f2i(sp.get("presence_penalty", 0.0)),
                _f2i(sp.get("frequency_penalty", 0.0)),
                _f2i(sp.get("repeat_penalty", 1.0)),
                int(sp.get("repeat_last_n", 64)),
            ])
        st, body = self._call(23, payload)
        if st != 0 or len(body) < 12:
            raise RuntimeError(f"STEP_BATCH(k={k}) failed: {st}")
        arr = struct.unpack(f"<{len(body)//4}i", body)
        rk, elapsed_us, free_p = arr[0], arr[1], arr[2]
        self.pool_free_pages = free_p
        self.pool_used_pages = max(0, self.pool_total_pages - free_p)
        outs: list[tuple[int, bool, int]] = []
        for i in range(rk):
            base = 3 + i * 3
            outs.append((arr[base], bool(arr[base + 1]), arr[base + 2]))
        return outs, elapsed_us

    def _ipc_step_batch_spec(
        self, jobs: list[_SlotJob]
    ) -> tuple[list[tuple[int, bool, list[int], int, int]], int]:
        k = len(jobs)
        ranks = [j.priority_rank for j in jobs]
        mixed_prio = (min(ranks) < max(ranks)) if ranks else False
        min_rank = min(ranks) if ranks else 0
        payload = [k]
        for j in jobs:
            sp = j.sample_params
            rem = max(1, j.max_tokens - j.generated)
            prio_flag = 1 if (mixed_prio and j.priority_rank == min_rank) else 0
            payload.extend([
                j.slot_id,
                rem,
                _f2i(sp.get("temperature", 1.0)),
                _f2i(sp.get("top_p", 1.0)),
                _f2i(sp.get("min_p", 0.005)),
                int(sp.get("top_k", 0)),
                int(sp.get("seed", 0)) & 0x7FFFFFFF,
                1 if j.first_step else 0,
                _f2i(sp.get("presence_penalty", 0.0)),
                _f2i(sp.get("frequency_penalty", 0.0)),
                _f2i(sp.get("repeat_penalty", 1.0)),
                int(sp.get("repeat_last_n", 64)),
                0,  # budget_hint: 0 = auto priority-aware row allocation
                prio_flag,
            ])
        st, body = self._call(30, payload)
        if st != 0 or len(body) < 12:
            raise RuntimeError(f"STEP_BATCH_SPEC(k={k}) failed: {st}")
        arr = struct.unpack(f"<{len(body)//4}i", body)
        rk, elapsed_us, free_p = arr[0], arr[1], arr[2]
        self.pool_free_pages = free_p
        self.pool_used_pages = max(0, self.pool_total_pages - free_p)
        outs: list[tuple[int, bool, list[int], int, int]] = []
        idx = 3
        for _ in range(rk):
            status = arr[idx]
            stopped = bool(arr[idx + 1])
            drafted = arr[idx + 2]
            accepted = arr[idx + 3]
            n_toks = max(0, arr[idx + 4])
            toks = list(arr[idx + 5 : idx + 5 + n_toks])
            idx += 5 + n_toks
            outs.append((status, stopped, toks, drafted, accepted))
        return outs, elapsed_us

    def _ipc_save(self, slot_id: int, snap_id: int) -> int:
        self._ipc_select_slot(slot_id)
        st, body = self._call(6, [snap_id])
        if st != 0:
            raise RuntimeError(f"SAVE({snap_id}) failed: {st}")
        lo, hi = struct.unpack("<II", body[:8])
        return lo | (hi << 32)

    def _ipc_load(self, slot_id: int, snap_id: int) -> bool:
        self._ipc_select_slot(slot_id)
        st, _ = self._call(7, [snap_id])
        self._refresh_pool_info()
        return st == 0

    def _ipc_drop(self, snap_id: int):
        self._call(8, [snap_id])

    def _ipc_persist_snap(self, snap_id: int, disk_path: str) -> bool:
        plen, words = _pack_path_words(disk_path)
        st, _ = self._call(24, [snap_id, plen, *words])
        return st == 0

    def _ipc_restore_snap(self, snap_id: int, disk_path: str) -> bool:
        plen, words = _pack_path_words(disk_path)
        st, _ = self._call(26, [snap_id, plen, *words])
        return st == 0

    ENGINE_PICTURES = 32                        # engine.cpp, EncodeOrGetImage: the one unused for longest goes

    def _ipc_encode_image(self, raw_bytes: bytes) -> tuple[int, int] | None:
        if not self.has_vision or not raw_bytes:
            return None
        digest = hashlib.sha256(raw_bytes).digest()
        h0, h1, h2, h3 = struct.unpack("<4I", digest[:16])
        nbytes = len(raw_bytes)
        pad = (-nbytes) & 3
        padded = raw_bytes + (b"\x00" * pad)
        n_words = len(padded) // 4
        assert self.proc is not None and self.proc.stdin is not None
        hdr = struct.pack("<ii5I", 16, 5 + n_words, h0, h1, h2, h3, nbytes)
        self.proc.stdin.write(hdr + padded)
        self.proc.stdin.flush()
        status, n = struct.unpack("<ii", self._read_exact(8))
        body = self._read_exact(4 * n) if n > 0 else b""
        if status != 0 or len(body) < 16:
            return None
        img_id, n_vis, _w, _h = struct.unpack("<4i", body[:16])
        self._img_digest[img_id] = hashlib.sha256(self._encoder_id() + digest).digest()
        self._img_live[img_id] = digest
        self._img_live.move_to_end(img_id)
        while len(self._img_live) > self.ENGINE_PICTURES:
            self._img_live.popitem(last=False)
        return (img_id, n_vis) if n_vis > 0 else None

    # -------------------- RAM + SSD Prefix Cache Management --------------------

    def _encoder_id(self) -> bytes:
        p = self.mmproj_path
        return f"{os.path.basename(p)}:{os.path.getsize(p)}|".encode() if p and os.path.exists(p) else b""

    def _tok_hash(self, tokens: list[int]) -> str:
        """Identity of a state. Picture rows are negative numbers -(number << 16 | row) - 1, and the number only means something
        in this engine run (it starts at 1 again), so for pictures the hash takes their content and the order they come in."""
        if tokens and min(tokens) < 0:
            return self._pic_hash(tokens, len(tokens))
        raw = struct.pack(f"<{len(tokens)}i", *tokens) if tokens else b""
        return hashlib.sha256(raw).hexdigest()[:24]

    def _pic_hash(self, tokens: list[int], n: int) -> str:
        """Hash of tokens[:n]. One prompt is compared with many snapshots, so its form without the numbers is kept."""
        kept, raw, first = self._pic_norm
        if kept != tokens:
            order: dict[int, int] = {}
            first, norm = [], []
            for at, t in enumerate(tokens):
                if t < 0:
                    num = -(t + 1) >> 16
                    if num not in order:
                        order[num] = len(order)
                        first.append((at, num))
                    t = -((order[num] << 16) | (-(t + 1) & 0xFFFF)) - 1
                norm.append(t)
            raw = struct.pack(f"<{len(norm)}i", *norm)
            self._pic_norm = (list(tokens), raw, first)
        h = hashlib.sha256(b"PIC1")
        for at, num in first:
            if at < n:
                h.update(self._img_digest.get(num) or os.urandom(32))   # unknown number: equal to nothing
        h.update(memoryview(raw)[: 4 * n])
        return h.hexdigest()[:24]

    def _starts_with(self, prompt_ids: list[int], e: PrefixEntry | DiskPrefixEntry) -> bool:
        """Is snapshot `e` a start of this prompt? With pictures the numbers may differ or be somebody else's: the hash decides."""
        n = len(e.tokens)
        if n > len(prompt_ids):
            return False
        if not e.pictures:
            return prompt_ids[:n] == e.tokens
        return prompt_ids[:e.pictures] == e.tokens[:e.pictures] and self._pic_hash(prompt_ids, n) == e.tok_hash

    def _scan_disk_cache(self):
        self._disk_snaps.clear()
        self._disk_bytes = 0
        if not self.disk_dir:
            return
        files: list[tuple[float, Path]] = []
        try:
            for p in Path(self.disk_dir).glob("*.nemosnap"):
                try:
                    st = p.stat()
                    files.append((st.st_mtime, p))
                except OSError:
                    pass
        except OSError:
            return
        files.sort(key=lambda x: x[0])  # oldest first -> LRU order
        loaded = 0
        for mtime, p in files:
            try:
                sz = p.stat().st_size
                with p.open("rb") as f:
                    hdr_b = f.read(self.DISK_HDR_SIZE)
                    if len(hdr_b) != self.DISK_HDR_SIZE:
                        continue
                    magic, sh, pos, _has_l, n_tok, *_rest = struct.unpack(self.DISK_HDR_FMT, hdr_b)
                    if magic != self.DISK_MAGIC or pos <= 0 or pos > self.max_ctx:
                        continue
                    if sh != self.state_hash:
                        continue
                    if n_tok * 4 > sz - self.DISK_HDR_SIZE:   # damaged header: do not allocate by it
                        continue
                    tok_b = f.read(n_tok * 4)
                    if len(tok_b) != n_tok * 4:
                        continue
                    toks = list(struct.unpack(f"<{n_tok}i", tok_b))
                # Pictures: the numbers inside are another run's, only the name tells which pictures.
                th = p.name.split("_")[0] if toks and min(toks) < 0 else self._tok_hash(toks)
                self._disk_snaps[th] = DiskPrefixEntry(
                    path=str(p), tokens=toks, tok_hash=th, nbytes=sz, mtime=mtime
                )
                self._disk_bytes += sz
                loaded += 1
            except Exception:
                continue
        if loaded > 0:
            print(
                f"[tobu-mistral5-nano] SSD prefix cache: indexed {loaded} snapshots "
                f"({self._disk_bytes / (1024*1024):.1f} MiB) from {self.disk_dir}",
                file=sys.stderr, flush=True,
            )

    def _evict_ram(self, keep_snap: int = -1):
        while self._ram_bytes > self.cache_max_bytes and len(self._ram_snaps) > 1:
            victim_id = None
            for sid, e in self._ram_snaps.items():
                if sid != keep_snap and e.kind != "system":
                    victim_id = sid
                    break
            if victim_id is None:
                for sid in self._ram_snaps:
                    if sid != keep_snap:
                        victim_id = sid
                        break
            if victim_id is None:
                break
            e = self._ram_snaps.pop(victim_id)
            self._ram_bytes -= e.nbytes
            self._ipc_drop(victim_id)

    def _evict_disk(self, keep_hash: str = ""):
        while self._disk_bytes > self.disk_max_bytes and len(self._disk_snaps) > 1:
            victim_h = None
            for th in self._disk_snaps:
                if th != keep_hash:
                    victim_h = th
                    break
            if victim_h is None:
                break
            e = self._disk_snaps.pop(victim_h)
            self._disk_bytes -= e.nbytes
            try:
                os.unlink(e.path)
            except OSError:
                pass

    def _save_snapshot_from_slot(self, slot_id: int, tokens: list[int], kind: str) -> None:
        if self.cache_max_bytes <= 0 or len(tokens) < 128:
            return
        th = self._tok_hash(tokens)
        for entry in self._ram_snaps.values():
            if entry.tok_hash == th and len(entry.tokens) == len(tokens) and (entry.pictures or entry.tokens == tokens):
                entry.last_used = time.time()
                self._ram_snaps.move_to_end(entry.snap_id)
                if self.disk_dir and th not in self._disk_snaps:
                    self._persist_entry_to_disk(entry)
                return

        snap_id = self._next_snap_id
        self._next_snap_id += 1
        nbytes = self._ipc_save(slot_id, snap_id)
        entry = PrefixEntry(
            snap_id=snap_id,
            tokens=list(tokens),
            tok_hash=th,
            nbytes=nbytes,
            kind=kind,
            last_used=time.time(),
        )
        self._ram_snaps[snap_id] = entry
        self._ram_bytes += nbytes
        self._evict_ram(keep_snap=snap_id)
        if self.disk_dir and th not in self._disk_snaps:
            self._persist_entry_to_disk(entry)

    def _persist_entry_to_disk(self, entry: PrefixEntry) -> None:
        if not self.disk_dir or self.disk_max_bytes <= 0:
            return
        disk_path = str(Path(self.disk_dir) / f"{entry.tok_hash}_{len(entry.tokens)}.nemosnap")
        if self._ipc_persist_snap(entry.snap_id, disk_path):
            try:
                sz = os.path.getsize(disk_path)
            except OSError:
                sz = entry.nbytes
            entry.disk_path = disk_path
            self._disk_snaps[entry.tok_hash] = DiskPrefixEntry(
                path=disk_path,
                tokens=list(entry.tokens),
                tok_hash=entry.tok_hash,
                nbytes=sz,
                mtime=time.time(),
            )
            self._disk_snaps.move_to_end(entry.tok_hash)
            self._disk_bytes += sz
            self._evict_disk(keep_hash=entry.tok_hash)

    def _find_best_prefix_and_load(self, slot_id: int, prompt_ids: list[int]) -> tuple[int, str, float]:
        """Loads longest matching RAM or SSD prefix snapshot into `slot_id`."""
        n = len(prompt_ids)
        best_ram: PrefixEntry | None = None
        best_ram_len = 0
        for e in self._ram_snaps.values():
            el = len(e.tokens)
            max_el = (n - 1) if e.kind == "system" else n
            if el > best_ram_len and el <= max_el and self._starts_with(prompt_ids, e):
                best_ram = e
                best_ram_len = el

        best_disk: DiskPrefixEntry | None = None
        best_disk_len = 0
        for de in self._disk_snaps.values():
            el = len(de.tokens)
            if el > best_disk_len and el <= n and self._starts_with(prompt_ids, de):
                best_disk = de
                best_disk_len = el

        for c in (best_ram, best_disk):
            if c is not None and c.pictures:
                c.tokens = prompt_ids[: len(c.tokens)]              # from now on under this run's picture numbers

        if best_ram is not None and best_ram_len >= best_disk_len:
            t0 = time.perf_counter()
            if self._ipc_load(slot_id, best_ram.snap_id):
                load_ms = (time.perf_counter() - t0) * 1000.0
                best_ram.last_used = time.time()
                self._ram_snaps.move_to_end(best_ram.snap_id)
                self.stats["cache_hits_snapshot"] += 1
                return best_ram_len, "ram", load_ms
            return -1, "pool_full", 0.0

        if best_disk is not None and best_disk_len > 0:
            t0 = time.perf_counter()
            snap_id = self._next_snap_id
            self._next_snap_id += 1
            if self._ipc_restore_snap(snap_id, best_disk.path):
                entry = PrefixEntry(
                    snap_id=snap_id,
                    tokens=list(best_disk.tokens),
                    tok_hash=best_disk.tok_hash,
                    nbytes=best_disk.nbytes,
                    kind="prompt",
                    last_used=time.time(),
                    disk_path=best_disk.path,
                )
                self._ram_snaps[snap_id] = entry
                self._ram_bytes += entry.nbytes
                self._evict_ram(keep_snap=snap_id)
                if self._ipc_load(slot_id, snap_id):
                    load_ms = (time.perf_counter() - t0) * 1000.0
                    if best_disk.tok_hash in self._disk_snaps:      # making room in RAM can have pushed it out
                        self._disk_snaps.move_to_end(best_disk.tok_hash)
                    self.stats["cache_hits_disk"] += 1
                    return best_disk_len, "disk", load_ms
                return -1, "pool_full", 0.0

        self._ipc_reset_slot(slot_id)
        self.stats["cache_misses"] += 1
        return 0, "miss", 0.0

    # -------------------- Public Multi-Slot API --------------------

    def encode_image(self, raw_bytes: bytes) -> tuple[int, int] | None:
        """Thread-safe GPU image encoding via scheduler loop."""
        if not self.has_vision or not raw_bytes:
            return None
        ev = threading.Event()
        res_box: list[Any] = [None]
        with self._sched_cond:
            if self.fatal:
                raise EngineDiedError(self.fatal)
            self._img_reqs.append((raw_bytes, res_box, ev))
            self._sched_cond.notify_all()
        ev.wait()
        if self.fatal:
            raise EngineDiedError(self.fatal)
        if res_box[0] is not None:
            self._brought.__dict__.setdefault("pictures", {})[res_box[0][0]] = (hashlib.sha256(raw_bytes).digest(), raw_bytes)
        return res_box[0]

    # Backward-compatible alias used by nemo_server._encode_prompt
    encode_image_locked = encode_image

    def submit_request(
        self,
        job_id: str,
        prompt_ids: list[int],
        system_prefix_len: int,
        sample_params: dict[str, Any],
        max_tokens: int,
        priority_rank: int = 2,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> RequestHandle:
        if len(prompt_ids) >= self.max_ctx:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_context {self.max_ctx}")
        job = _SlotJob(
            job_id=job_id,
            prompt_ids=list(prompt_ids),
            system_prefix_len=int(system_prefix_len),
            sample_params=dict(sample_params),
            max_tokens=int(max_tokens),
            priority_rank=int(priority_rank),
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
            pictures=self._brought.__dict__.pop("pictures", {}),
        )
        with self._sched_cond:
            if self.fatal:
                raise EngineDiedError(self.fatal)
            self._waiting_jobs.append(job)
            self._sched_cond.notify_all()
        return RequestHandle(job, self._wake_sched)

    def _wake_sched(self):
        with self._sched_cond:
            self._sched_cond.notify_all()

    # -------------------- Continuous-Batching Fair Scheduler Loop --------------------

    def _pages_for(self, n_tokens: int) -> int:
        ps = max(1, self.pool_page_size)
        return (n_tokens + ps - 1) // ps

    def _reserved_prefill_pages(self) -> int:
        """Pages promised to the prompts that are being read. Admission and decoding both leave them alone."""
        need = 0
        for j in self._active_slots.values():
            if j.state == "prefill":
                cur_p = self._pages_for(j.cur_pos)
                tgt_p = self._pages_for(len(j.prompt_ids) + self.pool_page_size)
                need += max(0, tgt_p - cur_p)
        return need

    def _decodable(self) -> list[_SlotJob]:
        """Slots that can generate now. While the free KV pages are promised to a prompt, all of them wait for it."""
        jobs = [j for j in self._active_slots.values() if j.state == "decode" and not j.paused_kv and not j.stop_ev.is_set()]
        promised = self._reserved_prefill_pages()
        return [] if promised and self.pool_total_pages > 0 and self.pool_free_pages - promised < len(jobs) else jobs

    def _finish_job(
        self,
        j: _SlotJob,
        save_turn: bool,
        err: Exception | None = None,
        final_tokens_ev: tuple[Any, ...] | None = None,
    ):
        sid = j.slot_id
        try:
            if sid >= 0:
                if save_turn and not j.aborted and not j.stop_ev.is_set() and len(j.live_tokens) >= 128:
                    self._save_snapshot_from_slot(sid, j.live_tokens, "turn")
                self._ipc_reset_slot(sid)
        except Exception as ex:
            if err is None:
                err = ex
        finally:
            j.state = "done"
            if sid >= 0 and sid in self._active_slots:
                del self._active_slots[sid]
                self._free_slot_ids.append(sid)
                self._free_slot_ids.sort()
            if err is not None:
                j.event_q.put(("error", err))
            else:
                if final_tokens_ev is not None:
                    j.event_q.put(final_tokens_ev)
                j.event_q.put(("done",))
            # Resume any paused_kv decoding slots now that pages were freed
            for other in self._active_slots.values():
                if other.paused_kv:
                    other.paused_kv = False

    def _sched_main(self):
        try:
            self._sched_loop()
        except Exception as ex:
            traceback.print_exc(file=sys.stderr)
            self.fatal = self.fatal or f"scheduler stopped ({ex})"
        if self.fatal:
            self._fail_all(EngineDiedError(self.fatal))

    def _fail_all(self, err: Exception):
        """The engine is lost: every request ends with an error."""
        with self._sched_cond:
            waiters, self._waiting_jobs = self._waiting_jobs, []
            events = [r[-1] for r in self._img_reqs]
        for w in waiters:
            w.event_q.put(("error", err))
        for j in list(self._active_slots.values()):
            self._finish_job(j, save_turn=False, err=err)
        for ev in events:
            ev.set()

    def _sched_loop(self):
        while not self.fatal:
            # 1) Pull pending image encoding requests & check wait condition
            with self._sched_cond:
                while (
                    self._running
                    and not self._waiting_jobs
                    and not self._active_slots
                    and not self._img_reqs
                ):
                    self._sched_cond.wait(timeout=0.2)
                if not self._running and not self._active_slots:
                    break
                img_batch = list(self._img_reqs)
                self._img_reqs.clear()

            for raw_b, box, ev in img_batch:
                try:
                    box[0] = self._ipc_encode_image(raw_b)
                except Exception:
                    box[0] = None
                finally:
                    ev.set()

            if not self._running:
                # Abort any remaining active/waiting jobs on shutdown
                with self._sched_cond:
                    waiters = list(self._waiting_jobs)
                    self._waiting_jobs.clear()
                for w in waiters:
                    w.event_q.put(("error", ClientDisconnectedError("server shutting down")))
                for j in list(self._active_slots.values()):
                    j.aborted = True
                    self._finish_job(j, save_turn=False, err=ClientDisconnectedError("server shutting down"))
                break

            # 2) Drop cancelled/disconnected jobs immediately (freeing their KV pages!)
            with self._sched_cond:
                still_wait: list[_SlotJob] = []
                for w in self._waiting_jobs:
                    if w.stop_ev.is_set() or (w.cancel_cb and w.cancel_cb()):
                        w.event_q.put(("error", ClientDisconnectedError("client disconnected while queued")))
                    else:
                        still_wait.append(w)
                self._waiting_jobs = still_wait

            for j in list(self._active_slots.values()):
                if j.stop_ev.is_set() or (j.cancel_cb and j.cancel_cb()):
                    j.aborted = True
                    self._finish_job(j, save_turn=False, err=None)

            # 3) Admit waiting jobs into free slots (priority-ordered, paged-KV-pool-guarded: NEVER OOM!)
            with self._sched_cond:
                self._waiting_jobs.sort(key=lambda x: (x.priority_rank, x.enqueue_t))
                admit_candidates = list(self._waiting_jobs)

            for w in admit_candidates:
                if not self._free_slot_ids:
                    break
                need_pages = self._pages_for(len(w.prompt_ids) + self.pool_page_size)
                if self.pool_total_pages > 0:
                    if not self._active_slots and need_pages > self.pool_total_pages:
                        with self._sched_cond:
                            if w in self._waiting_jobs:
                                self._waiting_jobs.remove(w)
                        w.event_q.put((
                            "error",
                            ValueError(
                                f"Prompt ({len(w.prompt_ids)} tok, {need_pages} pages) exceeds "
                                f"KV pool capacity ({self.pool_total_pages * self.pool_page_size} tok)"
                            ),
                        ))
                        continue
                    decode_reserve = 16 if self._active_slots else 0
                    avail = self.pool_free_pages - self._reserved_prefill_pages() - decode_reserve
                    if avail < need_pages:
                        self.stats["kv_pool_waits"] += 1
                        continue  # keep queued until another slot finishes & frees KV pages!

                with self._sched_cond:
                    if w not in self._waiting_jobs:
                        continue
                    self._waiting_jobs.remove(w)
                sid = self._free_slot_ids.pop(0)
                w.slot_id = sid
                w.state = "prefill"
                self._active_slots[sid] = w
                try:
                    cached, hit_type, load_ms = self._find_best_prefix_and_load(sid, w.prompt_ids)
                    if cached < 0:
                        # Pool transiently full on load -> put back in waiting_kv cleanly
                        del self._active_slots[sid]
                        self._free_slot_ids.append(sid)
                        self._free_slot_ids.sort()
                        w.slot_id = -1
                        w.state = "waiting_kv"
                        with self._sched_cond:
                            self._waiting_jobs.insert(0, w)
                        break
                    w.cur_pos = cached
                    w.cached_tokens = cached
                    w.hit_type = hit_type
                    w.load_ms = load_ms
                    w.live_tokens = list(w.prompt_ids[:cached])
                    if w.progress_cb:
                        w.progress_cb(cached, len(w.prompt_ids))
                    # Exact full-prompt snapshot hit -> immediately ready for decode!
                    if cached == len(w.prompt_ids):
                        self._complete_prefill(w)
                except Exception as ex:
                    self._finish_job(w, save_turn=False, err=ex)

            # 4) Partition active slots into decoding vs prefilling
            decoding = self._decodable()
            prefilling = [j for j in self._active_slots.values() if j.state == "prefill"]
            prefilling.sort(key=lambda x: (x.priority_rank, x.enqueue_t))

            # 5) Run Decode step(s)
            if decoding:
                if len(decoding) == 1 and not prefilling:
                    # Fast solo path: full PlanTree2 draft=3, 0% overhead vs v0.10.0!
                    self._run_solo_decode_cycle(decoding[0])
                    continue

                # Interleaved decode burst before running 1 prefill chunk (fairness!)
                burst = 8 if len(decoding) >= 2 else 4
                for _ in range(burst):
                    cur_dec = self._decodable()
                    if not cur_dec:
                        break
                    # Preempt decode burst early if a high-priority judge job just arrived for prefill
                    if prefilling and prefilling[0].priority_rank == 0:
                        break
                    if len(cur_dec) == 1:
                        self._run_solo_decode_cycle(cur_dec[0])
                    else:
                        self._run_batched_decode_step(cur_dec)

            # 6) Run 1 Prefill Chunk on highest-priority prefilling slot (chunked so decode never stalls!)
            prefilling = [j for j in self._active_slots.values() if j.state == "prefill" and not j.stop_ev.is_set()]
            went_on = bool(decoding)
            if prefilling:
                prefilling.sort(key=lambda x: (x.priority_rank, x.enqueue_t))
                top_prio = prefilling[0].priority_rank
                same_prio = [j for j in prefilling if j.priority_rank == top_prio]
                pj = same_prio[self._prefill_rr % len(same_prio)]
                self._prefill_rr += 1
                has_other_work = bool(decoding) or (len(prefilling) > 1)
                went_on |= self._run_prefill_chunk(pj, has_other_work)
            if not went_on and not any(j.stop_ev.is_set() for j in self._active_slots.values()):
                # Everybody waits for KV pages: nobody could ever go on. The newest request of the lowest class ends.
                j = max(self._active_slots.values(), key=lambda x: (x.priority_rank, x.enqueue_t), default=None)
                if j is not None:
                    self._finish_job(j, save_turn=False, err=RuntimeError("KV pool full: request stopped so that the others can finish"))

    def _complete_prefill(self, j: _SlotJob):
        n = len(j.prompt_ids)
        self._save_snapshot_from_slot(j.slot_id, j.prompt_ids, "prompt")
        prefill_toks = max(0, n - j.cached_tokens)
        self.stats["requests"] += 1
        self.stats["total_prompt_tokens"] += n
        self.stats["total_cached_tokens"] += j.cached_tokens
        self.stats["total_prefill_tokens"] += prefill_toks
        st = SyncStats(
            prompt_tokens=n,
            cached_tokens=j.cached_tokens,
            prefill_tokens=prefill_toks,
            hit_type=j.hit_type,
            load_ms=j.load_ms,
            prefill_ms=j.prefill_ms,
        )
        j.state = "decode"
        j.sync_sent = True
        j.event_q.put(("sync", st))

    def _run_prefill_chunk(self, j: _SlotJob, has_other_work: bool) -> bool:
        """-> False if the KV pool is full."""
        try:
            n = len(j.prompt_ids)
            # Full 4096-token chunks when solo (preserves 2,423 tok/s); 2048 when concurrent for low decode jitter!
            chunk_sz = min(self.batch_size, 2048) if has_other_work else self.batch_size
            target = n
            snap_sys = False
            if (
                not j.sys_snap_done
                and j.system_prefix_len >= 128
                and j.system_prefix_len > j.cur_pos
                and j.system_prefix_len < n - 32
            ):
                target = j.system_prefix_len
                snap_sys = True

            nxt = min(target, j.cur_pos + chunk_sz)
            delta = j.prompt_ids[j.cur_pos : nxt]
            sent = self._with_pictures(j, delta)
            nxt = j.cur_pos + len(sent)
            delta = delta[: len(sent)]
            is_final = (nxt == n)
            rc, new_pos, ms = self._ipc_append_chunk(j.slot_id, sent, compute_logits=is_final)
            if rc == -3:
                self.stats["kv_pool_waits"] += 1
                return False
            j.prefill_ms += ms
            j.cur_pos = new_pos
            j.live_tokens.extend(delta)
            if j.progress_cb:
                j.progress_cb(j.cur_pos, n)
            if snap_sys and j.cur_pos == j.system_prefix_len:
                j.sys_snap_done = True
                self._save_snapshot_from_slot(j.slot_id, j.live_tokens, "system")
            if is_final:
                j.pictures = {}
                self._complete_prefill(j)
        except Exception as ex:
            self._finish_job(j, save_turn=False, err=ex)
        return True

    def _with_pictures(self, j: _SlotJob, chunk: list[int]) -> list[int]:
        """The chunk as the engine has to get it. The engine reads blank rows for a picture it no longer has, so whatever has left
        since the request came in is encoded again, under a new number; with more pictures than the engine holds the chunk ends early."""
        nums: dict[int, None] = {}
        for at, t in enumerate(chunk):
            if t < 0:
                num = -(t + 1) >> 16
                if num not in nums and len(nums) == self.ENGINE_PICTURES:
                    chunk = chunk[:at]
                    break
                nums[num] = None

        def there(num: int) -> bool:
            return num in self._img_live and (num not in j.pictures or self._img_live[num] == j.pictures[num][0])
        if all(there(num) for num in nums):
            return chunk
        now: dict[int, int] = {}
        for num in sorted(nums, key=there, reverse=True):           # first those it has: used again, they are not the ones that go
            got = self._ipc_encode_image(j.pictures[num][1]) if num in j.pictures else None
            if got is None:
                raise RuntimeError("a picture of this request is no longer in the engine and could not be encoded again")
            self.stats["pictures_again"] += got[0] != num
            now[num] = got[0]
        return [t if t >= 0 else -((now[-(t + 1) >> 16] << 16) | (-(t + 1) & 0xFFFF)) - 1 for t in chunk]

    def _run_solo_decode_cycle(self, j: _SlotJob):
        try:
            rem = max(1, j.max_tokens - j.generated)
            rc, stopped, toks, meta = self._ipc_step_cycle(j.slot_id, rem, j.sample_params, j.first_step)
            if rc == -3:
                j.paused_kv = True
                self.stats["kv_pool_waits"] += 1
                return
            j.first_step = False
            self.stats["solo_cycles"] += 1
            if toks:
                if not (stopped and len(toks) == 1 and toks[0] == self.eos_id):
                    j.live_tokens.extend(toks)
                j.generated += len(toks)
                self.stats["total_gen_tokens"] += len(toks)
            self.stats["total_mtp_drafted"] += int(meta.get("drafted", 0))
            self.stats["total_mtp_accepted"] += int(meta.get("accepted", 0))
            done = stopped or (j.generated >= j.max_tokens) or (len(toks) == 0)
            if done:
                self._finish_job(j, save_turn=True, final_tokens_ev=("tokens", toks, True, meta))
            else:
                j.event_q.put(("tokens", toks, False, meta))
        except Exception as ex:
            self._finish_job(j, save_turn=False, err=ex)

    def _run_batched_decode_step(self, jobs: list[_SlotJob]):
        try:
            if self.batch_spec and self.draft_depth > 0 and self.has_mtp:
                outs_spec, elapsed_us = self._ipc_step_batch_spec(jobs)
                self.stats["batched_steps"] += 1
                for j, (status, stopped, toks, drafted, accepted) in sorted(zip(jobs, outs_spec), key=lambda row: row[1][0] != -3):
                    if status == -3:
                        j.paused_kv = True
                        self.stats["kv_pool_waits"] += 1
                        continue
                    if status != 0:
                        self._finish_job(j, save_turn=False, err=RuntimeError(f"slot {j.slot_id} batch spec error {status}"))
                        continue
                    j.first_step = False
                    if toks:
                        if not (stopped and len(toks) == 1 and toks[0] == self.eos_id):
                            j.live_tokens.extend(toks)
                        j.generated += len(toks)
                        self.stats["total_gen_tokens"] += len(toks)
                    self.stats["total_mtp_drafted"] += int(drafted)
                    self.stats["total_mtp_accepted"] += int(accepted)
                    done = stopped or (j.generated >= j.max_tokens) or (len(toks) == 0)
                    meta = {
                        "cycles": 1,
                        "drafted": int(drafted),
                        "accepted": int(accepted),
                        "elapsed_us": elapsed_us,
                        "batch": len(jobs),
                    }
                    if done:
                        self._finish_job(j, save_turn=True, final_tokens_ev=("tokens", toks, True, meta))
                    else:
                        j.event_q.put(("tokens", toks, False, meta))
                return

            outs, elapsed_us = self._ipc_step_batch(jobs)
            self.stats["batched_steps"] += 1
            # Pause the slots without a KV page first: a slot that ends in this step frees pages and wakes them.
            for j, (status, stopped, tok) in sorted(zip(jobs, outs), key=lambda row: row[1][0] != -3):
                if status == -3:
                    j.paused_kv = True
                    self.stats["kv_pool_waits"] += 1
                    continue
                if status != 0:
                    self._finish_job(j, save_turn=False, err=RuntimeError(f"slot {j.slot_id} batch error {status}"))
                    continue
                j.first_step = False
                toks = [tok] if (tok != 0 or not stopped) else []
                if stopped and tok == self.eos_id:
                    toks = [tok]
                elif toks:
                    j.live_tokens.extend(toks)
                j.generated += len(toks)
                self.stats["total_gen_tokens"] += len(toks)
                done = stopped or (j.generated >= j.max_tokens)
                meta = {"cycles": 1, "drafted": 0, "accepted": 0, "elapsed_us": elapsed_us, "batch": len(jobs)}
                if done:
                    self._finish_job(j, save_turn=True, final_tokens_ev=("tokens", toks, True, meta))
                else:
                    j.event_q.put(("tokens", toks, False, meta))
        except Exception as ex:
            for j in jobs:
                self._finish_job(j, save_turn=False, err=ex)

    # -------------------- Telemetry & Inspection --------------------

    def slot_info(self) -> dict[str, Any]:
        with self._sched_cond:
            busy = len(self._active_slots)
            prefilling = sum(1 for j in self._active_slots.values() if j.state == "prefill")
            decoding = sum(1 for j in self._active_slots.values() if j.state == "decode")
            paused_kv = sum(1 for j in self._active_slots.values() if j.paused_kv)
            waiting_kv = len(self._waiting_jobs)
        return {
            "total": self.num_slots,
            "busy": busy,
            "free": max(0, self.num_slots - busy),
            "prefilling": prefilling,
            "decoding": decoding,
            "paused_kv": paused_kv,
            "waiting_kv": waiting_kv,
        }

    def kv_pool_info(self) -> dict[str, Any]:
        return {
            "total_pages": self.pool_total_pages,
            "used_pages": self.pool_used_pages,
            "free_pages": self.pool_free_pages,
            "page_size": self.pool_page_size,
            "pool_tokens": self.pool_total_pages * self.pool_page_size,
            "used_tokens": self.pool_used_pages * self.pool_page_size,
            "free_tokens": self.pool_free_pages * self.pool_page_size,
            "kv_bytes_per_tok": self.kv_bytes_per_tok,
            "pool_gib": round((self.pool_total_pages * self.pool_page_size * self.kv_bytes_per_tok) / (1024**3), 3),
        }

    def telemetry(self) -> dict[str, Any]:
        pt = self.stats["total_prompt_tokens"]
        ct = self.stats["total_cached_tokens"]
        dr = self.stats["total_mtp_drafted"]
        ac = self.stats["total_mtp_accepted"]
        return {
            **self.stats,
            "cache_hit_token_pct": round(100.0 * ct / pt, 2) if pt else 0.0,
            "mtp_accept_pct": round(100.0 * ac / dr, 2) if dr else 0.0,
            "cache_entries": len(self._ram_snaps),
            "cache_bytes": self._ram_bytes,
            "cache_mb": round(self._ram_bytes / (1024 * 1024), 1),
            "cache_max_mb": round(self.cache_max_bytes / (1024 * 1024), 1),
            "disk_cache_enabled": bool(self.disk_dir),
            "disk_entries": len(self._disk_snaps),
            "disk_mb": round(self._disk_bytes / (1024 * 1024), 1),
            "disk_max_mb": round(self.disk_max_bytes / (1024 * 1024), 1),
            "slots": self.slot_info(),
            "kv_pool": self.kv_pool_info(),
        }
