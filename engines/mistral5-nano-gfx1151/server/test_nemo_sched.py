#!/usr/bin/env python3
"""Pictures, prefix cache and KV pages with a fake engine (no GPU).

The fake keeps the token list of every slot and snapshot and "generates" tokens that depend only on the slot's full
history. A picture enters the history with its content, not with its number. A wrong restore therefore changes the output.
"""
from __future__ import annotations

import hashlib
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nemo_engine as ne  # noqa: E402
from nemo_format import make_vision_token_ids  # noqa: E402


class FakeEngine(ne.NemoEngineClient):
    """NemoEngineClient whose IPC layer is a small deterministic model of the C++ engine."""

    def __init__(self, pool_tokens=393216, slots=4, disk_dir=None, cache_gb=40.0):
        super().__init__("bin", "model", context_length=393216, num_slots=slots, disk_dir=disk_dir, cache_max_gb=cache_gb)
        self.pool_total_pages = self.pool_free_pages = pool_tokens // 256
        self.hw = {i: [] for i in range(slots)}                     # what the engine has read, pictures by content
        self.raw = {i: [] for i in range(slots)}                    # tokens as sent, picture numbers included
        self.snaps, self.files, self.pics, self.last_num = {}, {}, {}, 0
        self.has_vision, self.state_hash, self.broken = True, 7, False
        self.read: dict[str, list[int]] = {}                        # job -> everything its slot holds after the last chunk
        self.on_batch = None

    def _pool(self):
        used = sum(self._pages_for(len(t)) for t in self.hw.values())
        self.pool_used_pages, self.pool_free_pages = used, self.pool_total_pages - used

    def go(self):
        if self.disk_dir:
            self._scan_disk_cache()
        self._running = True
        self._sched_thread = threading.Thread(target=self._sched_loop, daemon=True)
        self._sched_thread.start()

    # -- IPC layer
    def _call(self, cmd_id, ints=None):
        raise AssertionError(f"raw command {cmd_id}")

    def _ipc_encode_image(self, raw_bytes):
        """The real method, talking to the fake below instead of to a process."""
        out: list[bytes] = []

        class Pipe:
            write, flush = (lambda _s, b: out.append(b)), (lambda _s: None)
        self.proc = type("P", (), {"stdin": Pipe(), "stdout": Pipe()})()
        self._reply = None

        def read(n):
            if self._reply is None:
                self._reply = self._encode(b"".join(out))
            got, self._reply = self._reply[:n], self._reply[n:]
            return got
        self._read_exact = read
        try:
            return super()._ipc_encode_image(raw_bytes)
        finally:
            self.proc = None

    def _encode(self, payload):
        """Numbers from 1 in every run, as in the C++ engine. The fake's pictures say how many tokens they have."""
        if self.broken:
            return struct.pack("<ii", -1, 0)
        cmd, _n, *_h, size = struct.unpack("<ii5I", payload[:28])
        assert cmd == 16
        data = payload[28:28 + size]
        num = next((i for i, d in self.pics.items() if d == data), None)
        if num is None:
            if len(self.pics) >= 32:
                self.pics.pop(next(iter(self.pics)))
            self.last_num = num = self.last_num + 1
        self.pics.pop(num, None)
        self.pics[num] = data
        return struct.pack("<ii4i", 0, 4, num, int(data.split()[0]), 1, 1)

    def _seen(self, t):
        if t >= 0:
            return t
        return row_of(self.pics.get((-(t + 1)) >> 16, b""), (-(t + 1)) & 0xFFFF)

    def _ipc_reset_slot(self, sid):
        self.hw[sid], self.raw[sid] = [], []
        self._pool()

    def _ipc_append_chunk(self, sid, ids, compute_logits):
        if self._pages_for(len(self.hw[sid]) + len(ids)) - self._pages_for(len(self.hw[sid])) > self.pool_free_pages:
            return -3, 0, 0.0
        self.hw[sid] = self.hw[sid] + [self._seen(t) for t in ids]
        self.raw[sid] = self.raw[sid] + list(ids)
        self.read[self._active_slots[sid].job_id] = list(self.hw[sid])
        self._pool()
        return 0, len(self.hw[sid]), 1.0

    def _gen(self, sid):
        if self._pages_for(len(self.hw[sid]) + 1) - self._pages_for(len(self.hw[sid])) > self.pool_free_pages:
            return None
        h = hashlib.sha256(struct.pack(f"<{len(self.hw[sid])}i", *self.hw[sid])).digest()
        t = 100 + int.from_bytes(h[:3], "little") % 50000
        self.hw[sid] = self.hw[sid] + [t]
        self.raw[sid] = self.raw[sid] + [t]
        self._pool()
        return t

    def _ipc_step_cycle(self, sid, left, sp, first):
        t = self._gen(sid)
        return (-3, False, [], {}) if t is None else (0, False, [t], {})

    def _ipc_step_batch(self, jobs):
        if self.on_batch:
            self.on_batch()
        got = [self._gen(j.slot_id) for j in jobs]
        return [(-3, False, 0) if t is None else (0, False, t) for t in got], 1000

    def _ipc_save(self, sid, snap):
        self.snaps[snap] = (list(self.hw[sid]), list(self.raw[sid]))
        return 11520 * len(self.hw[sid])

    def _ipc_load(self, sid, snap):
        hw, raw = self.snaps[snap]
        if self._pages_for(len(hw)) > self.pool_free_pages:
            return False
        self.hw[sid], self.raw[sid] = list(hw), list(raw)
        self._pool()
        return True

    def _ipc_drop(self, snap):
        self.snaps.pop(snap)

    def _ipc_persist_snap(self, snap, path):
        hw, raw = self.snaps[snap]
        self.files[path] = (list(hw), list(raw))
        Path(path).write_bytes(struct.pack(self.DISK_HDR_FMT, self.DISK_MAGIC, 7, len(raw), 0, len(raw), *[0] * 7)
                               + struct.pack(f"<{len(raw)}i", *raw))
        return True

    def _ipc_restore_snap(self, snap, path):
        self.snaps[snap] = self.files[path]
        return True

    # -- client side
    def ask(self, prompt, gen=6, name="r", rank=2):
        return self.submit_request(name, prompt, 0, {}, gen, priority_rank=rank)

    def idle(self):
        return wait_for(lambda: not self._active_slots and not self._waiting_jobs)


def row_of(content: bytes, k: int) -> int:
    return int.from_bytes(hashlib.sha256(content + bytes([k & 255, k >> 8])).digest()[:3], "little")


def collect(h):
    st = h.wait_sync()
    out = []
    for toks_, _stop, _m in h.iter_cycles():
        out += toks_
    return st, out


def toks(seed, n):
    return [1000 + (seed * 7919 + i * 31) % 90000 for i in range(n)]


def wait_for(cond, t=10.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


class Base(unittest.TestCase):
    def engine(self, **kw):
        e = FakeEngine(**kw)
        self.addCleanup(e.stop)
        return e

    def started(self, **kw):
        e = self.engine(**kw)
        e.go()
        return e

    def solo(self, prompt, gen=6):
        return collect(self.started().ask(prompt, gen))[1]

    def run_all(self, asks):
        """{name: handle} -> {name: answer or error text}; fails if a request hangs."""
        res = {}

        def one(k, h):
            try:
                res[k] = collect(h)[1]
            except Exception as ex:
                res[k] = str(ex)
        for k, h in asks.items():
            threading.Thread(target=one, args=(k, h), daemon=True).start()
        self.assertTrue(wait_for(lambda: len(res) == len(asks), 20), f"hangs, done so far: {list(res)}")
        return res


class DiskCache(Base):
    def test_file_that_leaves_while_it_is_loaded(self):
        """RAM and SSD are full: the snapshot is pushed out of the index while it is read. The request goes on."""
        with tempfile.TemporaryDirectory() as d:
            a = self.started(disk_dir=d)
            p = toks(1, 9000)
            out = collect(a.ask(p))[1]
            a.idle()
            a.stop()
            b = self.engine(disk_dir=d)
            b.files = a.files
            b.go()
            real = b._evict_ram

            def evict(keep_snap=-1):
                real(keep_snap)
                b._disk_snaps.clear()
            b._evict_ram = evict
            q = p + out + toks(3, 300)
            st, got = collect(b.ask(q))
            self.assertEqual((st.hit_type, got), ("disk", self.solo(q)))


class Pictures(Base):
    """A picture is its content. Its number in the engine starts again at 1 with every run."""

    def prompt(self, e, *pics, tail=300, start=3000):
        p = toks(1, start)
        for k, c in enumerate(pics):
            p += make_vision_token_ids(*e.encode_image(c)) + toks(20 + k, 40)
        return p + toks(2, tail)

    def run_one(self, folder, *pics, files=None):
        e = self.engine(disk_dir=folder)
        e.files = files or {}
        e.go()
        st, out = collect(e.ask(self.prompt(e, *pics)))
        self.assertTrue(e.idle())
        return e, st, out

    def fresh(self, *pics, **kw):
        e = self.started()
        return collect(e.ask(self.prompt(e, *pics, **kw)))[1]

    def expect(self, *pics, **kw):
        """Every row the engine should have read for this prompt."""
        class Numbers:
            known: dict = {}

            def encode_image(self, c):
                return self.known.setdefault(c, len(self.known) + 1), int(c.split()[0])
        n = Numbers()
        n.known = {}
        p = self.prompt(n, *pics, **kw)
        by_num = {v: k for k, v in n.known.items()}
        return [t if t >= 0 else row_of(by_num[-(t + 1) >> 16], -(t + 1) & 0xFFFF) for t in p]

    def test_other_picture_after_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            a, _st, out = self.run_one(d, b"900 cat")
            a.stop()
            _b, st, other = self.run_one(d, b"900 dog", files=a.files)
            self.assertEqual(other, self.fresh(b"900 dog"))
            self.assertNotEqual(other, out)
            self.assertLess(st.cached_tokens, 3900)

    def test_same_picture_after_a_restart_is_found(self):
        with tempfile.TemporaryDirectory() as d:
            a, _st, out = self.run_one(d, b"900 cat", b"400 dog")
            a.stop()
            b = self.engine(disk_dir=d)
            b.files = a.files
            b.go()
            b.encode_image(b"77 bird")                              # the numbers are different now
            p = self.prompt(b, b"900 cat", b"400 dog")
            st, got = collect(b.ask(p))
            self.assertEqual((got, st.hit_type), (out, "disk"))
            b.idle()
            p = p + got + toks(60, 300)                             # and the conversation goes on
            st, _got = collect(b.ask(p))
            self.assertGreater(st.cached_tokens, 3000 + 1300)
            self.assertEqual(b.read["r"][:len(p)], self.expect(b"900 cat", b"400 dog") + got + toks(60, 300))

    def test_order_of_pictures_counts(self):
        with tempfile.TemporaryDirectory() as d:
            a, _st, _o = self.run_one(d, b"900 cat", b"900 dog")
            a.stop()
            _b, _st, out = self.run_one(d, b"900 dog", b"900 cat", files=a.files)
            self.assertEqual(out, self.fresh(b"900 dog", b"900 cat"))

    def test_more_pictures_than_the_engine_holds(self):
        """The engine keeps 32 and reads blank rows for one that is gone."""
        for pics in ([b"10 p%d" % i for i in range(34)], [b"300 p%d" % i for i in range(34)],
                     [b"9 p%d" % (i % 70) for i in range(100)]):
            e = self.started()
            _st, out = collect(e.ask(self.prompt(e, *pics)))
            self.assertEqual(e.read["r"], self.expect(*pics))
            self.assertGreater(e.stats["pictures_again"], 0)

    def test_requests_with_20_each_at_the_same_time(self):
        """Encoded in turns, as from several connections, before any of them is read."""
        sets = {f"u{k}": [b"%d %s%d" % (60 + 200 * k, x, i) for i in range(20)] for k, x in enumerate((b"a", b"b", b"c"))}
        e, res, gate = self.started(), {}, threading.Barrier(3)

        def user(k):
            p = self.prompt(e, *sets[k])
            gate.wait(10)
            res[k] = collect(e.ask(p, name=k))[1]
        for k in sets:
            threading.Thread(target=user, args=(k,), daemon=True).start()
        self.assertTrue(wait_for(lambda: len(res) == 3, 20))
        for k, pics in sets.items():
            self.assertEqual(e.read[k], self.expect(*pics), k)

    def test_picture_that_cannot_be_encoded_again(self):
        pics = [b"60 p%d" % i for i in range(34)]
        e = self.started()
        p = self.prompt(e, *pics)
        e.broken = True
        with self.assertRaisesRegex(RuntimeError, "no longer in the engine"):
            collect(e.ask(p))
        e.broken = False
        self.assertFalse(e._active_slots)
        collect(e.ask(self.prompt(e, *pics)))                       # the server goes on
        self.assertEqual(e.read["r"], self.expect(*pics))

    def test_the_engine_holds_that_many(self):
        src = (HERE.parent / "engine/src/engine.cpp").read_text(encoding="utf-8")
        self.assertIn("if (vis_by_id_.size() >= %d) {" % ne.NemoEngineClient.ENGINE_PICTURES, src)


class KvPages(Base):
    def test_all_out_of_pages_does_not_hang(self):
        e = self.engine(pool_tokens=40 * 256)
        asks = {k: e.ask(toks(k, 1000), 4000) for k in range(3)}
        e.go()
        res = self.run_all(asks)
        done = [k for k, v in res.items() if not isinstance(v, str)]
        self.assertTrue(done, res)                                  # somebody finishes, the others are told why
        for k, v in res.items():
            self.assertTrue(k in done or "KV pool full" in v, v)
        for k in done:
            self.assertEqual(res[k], self.solo(toks(k, 1000), 4000))

    def test_one_request_that_fills_the_pool_alone(self):
        e = self.started(pool_tokens=8 * 256)
        self.assertIn("KV pool full", self.run_all({0: e.ask(toks(1, 1000), 4000)})[0])
        self.assertEqual(collect(e.ask(toks(2, 1000)))[1], self.solo(toks(2, 1000)))

    def test_generation_leaves_the_pages_of_an_admitted_prompt(self):
        """Three requests generate while a prompt is read that fits just now, but not together with all their answers."""
        long = toks(9, 380000)
        e = self.engine(pool_tokens=1512 * 256)                     # 9 pages + the prompt + the 16 that admission leaves free
        asks = {k: e.ask(toks(k, 600), 6000) for k in range(3)}
        asks[3] = e.ask(long)
        e.go()
        res = self.run_all(asks)
        self.assertEqual(res[3], self.solo(long))

    def test_pages_freed_in_the_same_step_are_used(self):
        """One request ends in the very step in which the next one finds no free page: that one goes on."""
        e, hit = self.engine(pool_tokens=24 * 256), []
        a, b = e.ask(toks(1, 200), 5000), e.ask(toks(2, 300), 3500)

        def end_first():
            if not hit and e.pool_free_pages == 0 and len(e.hw[b._job.slot_id]) % 256 == 0:
                a._job.max_tokens = a._job.generated + 1
                hit.append(1)
        e.on_batch = end_first
        e.go()
        res = self.run_all({"a": a, "b": b})
        self.assertTrue(hit)
        self.assertEqual(res["b"], self.solo(toks(2, 300), 3500))


if __name__ == "__main__":
    unittest.main()
