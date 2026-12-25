#!/usr/bin/env python3
"""Radeon AI PRO R9700 next to Strix Halo, without a GPU: the check before the start (made-up sysfs trees), the way back to
Strix Halo alone, and the end of the engine when a GPU stops answering (the real server with a small stand-in engine).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nemo_card  # noqa: E402
import nemo_server  # noqa: E402
from nemo_engine import EngineDiedError, NemoEngineClient  # noqa: E402

GIB = 1024**3


def machine(root: Path, card=0x7551, card_ver=120001, igpu=True, used=0.1, total=31.86, port="8.0 GT/s PCIe", lanes=4,
            avail=115.0, gtt=124.0, kernel="7.0.0-1-generic", dkms="") -> Path:
    """sysfs as on the test machine: the card shows 32 GT/s x16, only the bridge above it shows the cable."""
    def put(p: str, v):
        f = root / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{v}\n")
    nodes = "sys/class/kfd/kfd/topology/nodes"
    put(f"{nodes}/0/gpu_id", 0)
    put(f"{nodes}/0/properties", "simd_count 0")
    n = 1
    chain = "sys/devices/pci0000:00/0000:00:02.5"
    (root / "sys/bus/pci/devices").mkdir(parents=True, exist_ok=True)
    if card:
        put(f"{nodes}/{n}/gpu_id", 22709)
        put(f"{nodes}/{n}/properties", f"gfx_target_version {card_ver}\nvendor_id 4098\ndevice_id {card}\nlocation_id 50688\ndomain 0")
        n += 1
        for d, sp, w in ((chain, port, lanes), (f"{chain}/0000:c4:00.0", port, lanes), (f"{chain}/0000:c4:00.0/0000:c5:00.0", "32.0 GT/s PCIe", 16),
                         (f"{chain}/0000:c4:00.0/0000:c5:00.0/0000:c6:00.0", "32.0 GT/s PCIe", 16)):
            put(f"{d}/current_link_speed", sp)
            put(f"{d}/current_link_width", w)
        dev = f"{chain}/0000:c4:00.0/0000:c5:00.0/0000:c6:00.0"
        put(f"{dev}/mem_info_vram_total", int(total * GIB))
        put(f"{dev}/mem_info_vram_used", int(used * GIB))
        (root / "sys/bus/pci/devices/0000:c6:00.0").symlink_to(root / dev)
    if igpu:
        put(f"{nodes}/{n}/gpu_id", 18623)
        put(f"{nodes}/{n}/properties", "gfx_target_version 110501\nvendor_id 4098\ndevice_id 5510\nlocation_id 51200\ndomain 0")
        dev = "sys/devices/pci0000:00/0000:00:08.1/0000:c8:00.0"
        put(f"{dev}/mem_info_gtt_total", int(gtt * GIB))
        (root / "sys/bus/pci/devices/0000:c8:00.0").symlink_to(root / dev)
    put("proc/meminfo", f"MemTotal: 130000000 kB\nMemAvailable: {int(avail * 1024**2)} kB")
    put("proc/sys/kernel/osrelease", kernel)
    if dkms:
        put("sys/module/amdgpu/version", dkms)
    return root


class TestCheck(unittest.TestCase):
    def check(self, tokens=393216, hot=12.0, route="", **kw) -> nemo_card.Report:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = machine(Path(d.name), **kw)
        return nemo_card.check(tokens, hot, route, self.root)

    def test_the_tested_machine_is_fine(self):
        r = self.check()
        self.assertEqual((r.problems, r.warnings), ([], []))
        self.assertEqual(r.link, "PCIe 3.0 x4")                     # the cable, not the switch on the card
        self.assertEqual(nemo_card.igpu_index(self.root), 1)

    def test_faster_link(self):
        r = self.check(port="16.0 GT/s PCIe")
        self.assertEqual((r.link, r.warnings), ("PCIe 4.0 x4", []))

    def test_few_lanes_warn_but_run(self):
        r = self.check(lanes=1)
        self.assertTrue(r.ok)
        self.assertIn("slower", r.warnings[0])

    def test_idle_link_is_no_warning(self):
        r = self.check(port="2.5 GT/s PCIe")                        # what the test machine shows while nothing uses the card
        self.assertEqual((r.problems, r.warnings), ([], []))
        self.assertIn("idling", " ".join(r.facts))

    def test_link_under_load(self):
        self.check(port="2.5 GT/s PCIe")
        w = nemo_card.LinkWatch(self.root, 0.01)
        w.start()
        time.sleep(0.05)
        for f in self.root.glob("sys/devices/pci0000:00/0000:00:02.5/**/current_link_speed"):
            if f.read_text().startswith("2.5"):
                f.write_text("8.0 GT/s PCIe\n")
        time.sleep(0.05)
        self.assertEqual(w.end(), (8.0, 4))
        self.assertEqual(nemo_card.slow_link((8.0, 4)), "")
        self.assertIn("PCIe 1.0 x4", nemo_card.slow_link((2.5, 4)))

    def test_no_card(self):
        r = self.check(card=0)
        self.assertIn("no Radeon AI PRO R9700", r.problems[0])
        self.assertIsNone(nemo_card.igpu_index(self.root))          # one GPU: nothing to choose, as before

    def test_no_strix_halo(self):
        self.assertIn("gfx1151", self.check(igpu=False).problems[0])

    def test_other_card(self):
        r = self.check(card=0x7550, total=15.9)                     # 16 GB cards of the same family
        self.assertIn("GiB needed", r.problems[0])
        r = self.check(card=0x7550)
        self.assertTrue(r.ok)
        self.assertIn("only the Radeon AI PRO R9700", r.warnings[0])

    def test_card_in_use(self):
        self.assertIn("free on the card", self.check(used=14.0).problems[0])
        r = self.check(used=5.0)
        self.assertTrue(r.ok)
        self.assertIn("instead of 12 GiB", r.warnings[0])

    def test_smaller_context_fits(self):
        self.assertFalse(self.check(used=11.5).ok)
        self.assertTrue(self.check(used=11.5, tokens=65536).ok)

    def test_memory_driver_and_counts(self):
        r = self.check(avail=30, gtt=31, kernel="6.12.1", route="/no/such/file")
        self.assertTrue(r.ok)
        self.assertEqual(len(r.warnings), 4)
        self.assertIn("tested with Linux", self.check(dkms="6.16.6").warnings[0])

    def test_unreadable_sysfs_does_not_raise(self):
        r = nemo_card.check(393216, 12, "", Path("/no/such/root"))
        self.assertEqual(len(r.problems), 2)


class TestSettings(unittest.TestCase):
    """What reaches the engine with and without the card."""
    ENV = {"TOBU_NEMO_SPLIT_R9700": "1", "TOBU_NEMO_SPLIT_PF_CARD": "0.53", "TOBU_NEMO_HEAD_ROW_CUT": "1", "TOBU_NEMO_BATCH_SPEC": "1",
           "TOBU_NEMO_MTP_CAP_DEPTH": "1", "TOBU_NEMO_HEAD_CUT": "2"}

    def settings(self, card, env, two_gpus=0, **kw):
        a = argparse.Namespace(**{"draft": 5, "kv_pool_tokens": 0, "context": 65536, **kw})
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("TOBU_NEMO_", "ROCR_", "HIP_"))}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True), mock.patch.object(nemo_card, "igpu_index", return_value=two_gpus or None):
            return nemo_server.engine_settings(a, card)

    def test_card(self):
        s = self.settings(True, self.ENV)
        self.assertEqual((s["draft_depth"], s["kv_pool_tokens"], s["batch_spec"]), (5, 65536, True))
        self.assertTrue(set(self.ENV) <= set(s["extra_env"]))
        self.assertEqual(Path(s["extra_env"]["TOBU_NEMO_SPLIT_ROUTE_FILE"]).stat().st_size, 36 * 512 * 4)

    def test_way_back(self):
        s = self.settings(False, self.ENV, two_gpus=1)
        self.assertEqual(s["extra_env"], {"TOBU_NEMO_HEAD_CUT": "2", "ROCR_VISIBLE_DEVICES": "1"})
        self.assertEqual(s["draft_depth"], 3)
        self.assertNotIn("batch_spec", s)
        self.assertNotIn("call_limit_s", s)
        self.assertIn("TOBU_NEMO_SPLIT_R9700", s["drop_env"])

    def test_one_halo_as_before(self):
        s = self.settings(False, {"TOBU_NEMO_HEAD_CUT": "1"})
        s.pop("drop_env")
        self.assertEqual(s, {"extra_env": {"TOBU_NEMO_HEAD_CUT": "1"}, "draft_depth": 5, "kv_pool_tokens": 0})

    def test_preset_has_only_known_switches(self):
        keys = [ln.split("=")[0] for ln in (HERE.parent / "presets/r9700.env").read_text().splitlines() if ln and ln[0] != "#"]
        for k in keys:
            if k.startswith("TOBU_NEMO_") and k not in ("TOBU_NEMO_BATCH", "TOBU_NEMO_CACHE_GB", "TOBU_NEMO_KV_POOL_TOKENS", "TOBU_NEMO_DRAFT"):
                self.assertIn(k, nemo_server.CARD_SWITCHES)


FAKE = '''#!%s
import os, signal, struct, sys, time
I, O = sys.stdin.buffer, sys.stdout.buffer; pos = {}; cur = 0; seen = {}; dead = False
split = os.environ.get("TOBU_NEMO_SPLIT_R9700") == "1"
want = os.environ.get("NEMO_FAKE_TIMEOUT", ""); slots = int(sys.argv[sys.argv.index("--slots") + 1])
open(os.environ["NEMO_FAKE_LOG"], "a").write("start card=%%d draft=%%s pool=%%s" %% (split, sys.argv[sys.argv.index("--draft") + 1], "--kv-pool-tokens" in sys.argv) + chr(10))
if split and want == "start": print("no memory", file=sys.stderr); sys.exit(1)
def reply(st, *v):
    if dead: st, v = -4, ()
    O.write(struct.pack("<%%di" %% (len(v) + 2), st, len(v), *v)); O.flush()
    if dead: gone()
def gone():
    if ":noexit" in want: signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(3600)
    os._exit(86)
def go(kind):
    global dead
    seen[kind] = seen.get(kind, 0) + 1; key = kind + ":" + str(seen[kind]); hit = (want + ":").startswith(key + ":"); dead = dead or hit
    if hit and ":mute" in want: time.sleep(3600)
    time.sleep(0.003)
while len(h := I.read(8)) == 8:
    c, n = struct.unpack("<ii", h); d = struct.unpack("<%%di" %% n, I.read(4 * n))
    if c == 0: reply(0, 296, 65536, 1, 2, 0, 0, 0, 0, 0)
    elif c == 21: reply(0, slots, 65536, 1000, 0, 1000, 256, 1, 1, 0)
    elif c == 15: reply(0, 0, 0, 0, 0)
    elif c == 32: reply(0, 12000 * split, 137 * split, 2800, 32624, 12288 * split, split)
    elif c == 20: cur = d[0]; reply(0, pos.get(cur, 0), 0, 1000, 1000)
    elif c == 1: pos[cur] = 0; reply(0)
    elif c == 22: go("trunk"); pos[d[0]] = pos.get(d[0], 0) + n - 2; reply(0, pos[d[0]], 1, 0, 1000)
    elif c == 12: go("trunk"); pos[cur] = pos.get(cur, 0) + 1; reply(0, 0, 1, 137, 1, 0, 0, 1)
    elif c == 23:
        go("plain"); out = []
        for i in range(d[0]): out += [0, 0, 138]
        reply(0, d[0], 1, 1000, *out)
    elif c == 30:
        go("trunk"); go("joint"); out = []
        for i in range(d[0]): out += [0, 0, 1, 1, 2, 138, 138]
        reply(0, d[0], 1, 1000, *out)
    else: reply(-2)
''' % sys.executable

RUN = ("import sys, pathlib; sys.path.insert(0, %r); import test_nemo_server as t, nemo_server as n, nemo_card as c, test_nemo_card as m; "
       "real = c.check; root = pathlib.Path(sys.argv.pop(1)); c.check = lambda *a: real(*a[:3], root); watch = c.LinkWatch; c.LinkWatch = lambda: watch(root); "
       "n.TekkenTokenizer.from_gguf = classmethod(lambda cls, p: t.make_mini_tokenizer()); n.main()" % str(HERE))


class Server:
    """The real server as a process of its own."""

    def __init__(self, timeout_at: str = "", want_card: bool = True, slots: int = 3, limit: float = 3.0, **hw):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.err, self.log, binary = d / "stderr", d / "starts", d / "engine"
        binary.write_text(FAKE)
        os.chmod(binary, 0o755)
        machine(d / "root", **hw)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("TOBU_")}
        env.update(NEMO_FAKE_TIMEOUT=timeout_at, NEMO_FAKE_LOG=str(self.log), TOBU_LOOP_BRAKE="0")
        if want_card:
            env.update(TOBU_NEMO_SPLIT_R9700="1", TOBU_NEMO_BATCH_SPEC="1", TOBU_NEMO_SPLIT_HOT_EXPERTS_GB="12")
        run = RUN.replace("n.main()", f"n.ENGINE_CALL_LIMIT_S = {limit}; n.main()")
        with self.err.open("w") as e:
            self.p = subprocess.Popen([sys.executable, "-c", run, str(d / "root"), "--no-docker", "--bin", str(binary), "--model", "none", "--port", str(self.port),
                                       "--context", "65536", "--slots", str(slots), "--draft", "5"], env=env, stderr=e, stdout=e)
        end = time.time() + 15
        while self.get("/health")[0] != 200:
            if time.time() > end or self.p.poll() is not None:
                raise RuntimeError(self.err.read_text())
            time.sleep(0.05)

    def get(self, path: str) -> tuple[int, str]:
        """HTTP status and body, 0 = no server there."""
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read().decode()
        except OSError:
            return 0, ""

    def ask(self, stream: bool = True, path: str = "/v1/chat/completions", n: int = 400) -> tuple[int, str]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request("POST", path, json.dumps({"model": "mistral5-nano", "messages": [{"role": "user", "content": "hello"}], "max_tokens": n, "stream": stream}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode()

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.dir.cleanup()


class TestServer(unittest.TestCase):
    SAYS = "did not answer for 5 s"

    def start(self, *a, **k) -> Server:
        s = Server(*a, **k)
        self.addCleanup(s.close)
        return s

    def ends(self, s: Server):
        """Never healthy again, exit code 1."""
        seen, end = set(), time.monotonic() + 20
        while s.p.poll() is None:
            self.assertLess(time.monotonic(), end, "the server does not end")
            seen.add(s.get("/health")[0])
            time.sleep(0.02)
        self.assertLessEqual(seen, {503, 0})
        self.assertEqual(s.p.returncode, 1, s.err.read_text())
        self.assertIn("ENGINE LOST", s.err.read_text())

    def test_with_the_card(self):
        s = self.start()
        h = json.loads(s.get("/health")[1])
        self.assertTrue(h["card"]["used"])
        self.assertEqual((h["card"]["link"], h["card"]["hot_experts_per_layer"]), ("PCIe 3.0 x4", 137))
        self.assertEqual(s.log.read_text(), "start card=1 draft=5 pool=True\n")
        self.assertEqual(s.ask(n=5)[0], 200)

    def test_slow_link_is_reported(self):
        c = json.loads(self.start(port="2.5 GT/s PCIe").get("/health")[1])["card"]
        self.assertTrue(c["used"])
        self.assertEqual(c["link"], "PCIe 1.0 x4")
        self.assertIn("slower", c["warnings"][0])

    def test_without_the_card(self):
        for hw, why in (({"card": 0}, "no Radeon"), ({"used": 20.0}, "free on the card")):
            with self.subTest(why):
                s = self.start(**hw)
                h = json.loads(s.get("/health")[1])
                self.assertFalse(h["card"]["used"])
                self.assertIn(why, h["card"]["why_not"])
                self.assertEqual(s.log.read_text(), "start card=0 draft=3 pool=False\n")
                self.assertIn("THE CARD IS NOT USED", s.err.read_text())
                self.assertEqual(s.ask(n=5)[0], 200)

    def test_engine_does_not_start_with_the_card(self):
        s = self.start("start")
        self.assertEqual(s.log.read_text(), "start card=1 draft=5 pool=True\nstart card=0 draft=3 pool=False\n")
        self.assertIn("did not start with it", json.loads(s.get("/health")[1])["card"]["why_not"])
        self.assertEqual(s.ask(n=5)[0], 200)

    def test_card_not_asked_for(self):
        s = self.start(want_card=False)
        self.assertNotIn("card", json.loads(s.get("/health")[1]))
        self.assertEqual(s.log.read_text(), "start card=0 draft=5 pool=False\n")

    def test_four_users_draft_together_only_with_the_card(self):
        for want, at in ((True, "plain:1"), (False, "joint:1")):    # the other command would end the engine
            s = self.start(at, want_card=want)
            out: list = []
            th = [threading.Thread(target=lambda: out.append(s.ask(n=60))) for _ in range(3)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            self.assertEqual([st for st, _ in out], [200] * 3)
            self.assertTrue(all("[DONE]" in b for _, b in out), out)

    def test_gpu_stops_while_reading(self):
        s = self.start("trunk:1")
        st, body = s.ask(stream=False)
        self.assertEqual(st, 503)
        self.assertIn(self.SAYS, body)
        self.ends(s)

    def test_gpu_stops_while_writing(self):
        s = self.start("trunk:60")
        out: list = []
        th = [threading.Thread(target=lambda p=p: out.append(s.ask(path=p))) for p in ("/v1/chat/completions", "/v1/messages", "/v1/chat/completions", "/v1/messages")]
        for t in th:
            t.start()
        for t in th:
            t.join()
        self.assertEqual(len(out), 4)                               # three slots, the fourth was waiting
        for st, body in out:
            self.assertIn(st, (200, 503))
            self.assertIn(self.SAYS, body)
            self.assertNotIn("[DONE]", body)
        self.ends(s)

    def test_engine_hangs_in_its_exit(self):
        s = self.start("trunk:5:noexit")
        t = time.monotonic()
        self.assertIn(self.SAYS, s.ask()[1])
        self.assertLess(time.monotonic() - t, 2.5)                  # told by the engine, not by the time limit
        self.ends(s)

    def test_engine_goes_silent(self):
        s = self.start("trunk:5:mute:noexit")
        self.assertIn("no answer for 3 s", s.ask()[1])
        self.ends(s)

    def test_engine_killed_while_idle(self):
        s = self.start()
        self.assertEqual(s.ask(stream=False, n=5)[0], 200)
        kids = subprocess.run(["pgrep", "-P", str(s.p.pid)], capture_output=True, text=True).stdout.split()
        os.kill(int(kids[0]), signal.SIGKILL)
        time.sleep(0.05)
        self.ends(s)

    def test_normal_stop_is_no_failure(self):
        s = self.start()
        s.p.send_signal(signal.SIGTERM)
        self.assertEqual(s.p.wait(20), 0, s.err.read_text())
        self.assertIn("Clean exit", s.err.read_text())

    def test_pictures_do_not_wait_for_a_lost_engine(self):
        e = NemoEngineClient("bin", "model")
        e.has_vision = e._running = True
        e.fatal = "engine is gone"
        with self.assertRaises(EngineDiedError):
            e.encode_image(b"png")
        e.fatal = ""

        def broken(_raw):
            e.fatal = "engine is gone"
            raise EngineDiedError(e.fatal)
        e._ipc_encode_image = broken
        threading.Thread(target=e._sched_main, daemon=True).start()
        with self.assertRaises(EngineDiedError):
            e.encode_image(b"png")


if __name__ == "__main__":
    unittest.main(verbosity=2)
