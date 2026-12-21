#!/usr/bin/env python3
"""k31_clockd.py:
a node's GPU clock while the endpoint has no inference. It runs on every node of the fleet as root (systemd unit
k31-clockd.service; k31-install.sh clockd install puts it there), outside the containers: locking the clocks needs root
and the engine, the Pendant daemon and the front run as the fleet's user.

The front (k31_openai.py --idle-clock) is the only one that asks, over TCP on the management network, one line a
connection, one JSON line back:
    down    the GPU clock locked to --down (300,300 MHz): the front asks after its idle seconds with no job, no exchange
            and no command on the engine. Refused (state stays up) while the GPU is busy (utilization >= --guard %)
    up      the clock back to --up (the fleet's own cap, e.g. 300,2200 from gpu-clock-cap.service; "reset": no lock);
            the front asks before it hands a job or an exchange to the engine and waits for the answers
    state   the state, the SM clock, the utilization (and the power, when the GPU tells it)
While down it reads the utilization every 0.25 s and goes up by itself when the GPU is used (a request the front did
not wake for, another program). It goes up when it stops (SIGTERM), and a start finding the state file of a daemon
that died while down puts the clock up first. Only the addresses of --allow may ask. It writes nothing to the
storage (the state file is in /run, a tmpfs; nothing in the journal but errors).

    k31_clockd.py --port 8139 --allow 10.0.0.1 --up 300,2200 --down 300,300 [--guard 10] [--fake]
--fake: no GPU (a clock and a utilization in memory; POST-like line "fake busy" / "fake idle" makes it busy): the tests.
"""
import argparse
import ctypes
import json
import os
import signal
import socket
import socketserver
import sys
import threading
import time
from collections import deque

STATE_DIR = "/run/k31-clockd"
STATE_FILE = STATE_DIR + "/state"


class NvmlError(Exception):
    pass


class Nvml:
    """the first GPU through libnvidia-ml (the same calls as nvidia-smi -lgc / -rgc / --query-gpu)"""
    NVML_CLOCK_SM = 1

    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    def __init__(self):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = ctypes.c_char_p
        self.h = None
        self.open()

    def _ck(self, rc, what):
        if rc != 0:
            raise NvmlError(f"{what}: {self.lib.nvmlErrorString(rc).decode(errors='replace')} ({rc})")

    def open(self):
        self._ck(self.lib.nvmlInit_v2(), "nvmlInit")
        h = ctypes.c_void_p()
        self._ck(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)), "nvmlDeviceGetHandleByIndex")
        self.h = h

    def again(self, fn):
        """fn once more after opening NVML again (a driver reloaded under a long-lived daemon)"""
        try:
            return fn()
        except NvmlError:
            try:
                self.lib.nvmlShutdown()
            except Exception:
                pass
            self.open()
            return fn()

    def lock(self, lo, hi):
        self.again(lambda: self._ck(self.lib.nvmlDeviceSetGpuLockedClocks(self.h, ctypes.c_uint(lo), ctypes.c_uint(hi)), "lock the clocks"))

    def reset(self):
        self.again(lambda: self._ck(self.lib.nvmlDeviceResetGpuLockedClocks(self.h), "reset the clocks"))

    def sm(self):
        c = ctypes.c_uint()
        self.again(lambda: self._ck(self.lib.nvmlDeviceGetClockInfo(self.h, self.NVML_CLOCK_SM, ctypes.byref(c)), "the SM clock"))
        return c.value

    def util(self):
        u = self.Util()
        self.again(lambda: self._ck(self.lib.nvmlDeviceGetUtilizationRates(self.h, ctypes.byref(u)), "the utilization"))
        return u.gpu

    def power_w(self):
        p = ctypes.c_uint()
        try:
            self._ck(self.lib.nvmlDeviceGetPowerUsage(self.h, ctypes.byref(p)), "the power")
        except NvmlError:
            return None
        return round(p.value / 1000.0, 2)


class Fake:
    """no GPU (--fake): the clock follows the lock, the utilization is set by the line "fake busy" / "fake idle" """
    def __init__(self, up):
        self.lo, self.hi = up if up else (0, 2190)
        self.busy = 0

    def lock(self, lo, hi):
        self.lo, self.hi = lo, hi

    def reset(self):
        self.lo, self.hi = 0, 2190

    def sm(self):
        return min(self.hi, 2190)

    def util(self):
        return self.busy

    def power_w(self):
        return 4.0 if self.hi <= 300 else 8.5


def pair(s):
    if s == "reset":
        return None
    a, b = s.split(",")
    lo, hi = int(a), int(b)
    if not (0 < lo <= hi <= 10000):
        raise argparse.ArgumentTypeError(f"bad clocks {s}")
    return (lo, hi)


class Daemon:
    def __init__(self, gpu, up, down, guard):
        self.gpu, self.up_c, self.down_c, self.guard = gpu, up, down, guard
        self.lock = threading.Lock()
        self.state, self.since, self.by = "up", time.time(), "start"
        self.ev = deque(maxlen=64)      # the last changes (the line "log")
        self.errors = 0

    def note(self, what):
        self.ev.append(f"{time.strftime('%H:%M:%S')} {what}")

    def save(self):
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(STATE_FILE + ".new", "w") as f:
                f.write(self.state + "\n")
            os.replace(STATE_FILE + ".new", STATE_FILE)
        except OSError:
            pass

    def _apply_up(self):
        if self.up_c is None:
            self.gpu.reset()
        else:
            self.gpu.lock(*self.up_c)

    def go_up(self, by):
        with self.lock:
            t0 = time.time()
            self._apply_up()      # also when already up: an up answered is an up made sure of
            ms = round((time.time() - t0) * 1000, 2)
            if self.state != "up":
                self.state, self.since, self.by = "up", time.time(), by
                self.save()
                self.note(f"up ({by}, {ms} ms)")
            return ms

    def go_down(self, by):
        with self.lock:
            u = self.gpu.util()
            if u >= self.guard:
                self.note(f"down refused: the GPU is busy ({u} %)")
                return None, f"the GPU is busy ({u} %)"
            t0 = time.time()
            self.gpu.lock(*self.down_c)
            ms = round((time.time() - t0) * 1000, 2)
            if self.state != "down":
                self.state, self.since, self.by = "down", time.time(), by
                self.save()
                self.note(f"down ({by}, {ms} ms)")
            return ms, ""

    def view(self):
        out = {"state": self.state, "since_unix": round(self.since, 3), "by": self.by, "up": self.up_c or "reset", "down": self.down_c}
        try:
            out.update({"sm_mhz": self.gpu.sm(), "util": self.gpu.util(), "power_w": self.gpu.power_w()})
        except NvmlError as e:
            out["error"] = str(e)
        return out

    def watch(self):
        """while down: the GPU used (a job the front did not wake for, another program) puts it up by itself"""
        while True:
            time.sleep(0.25)
            if self.state != "down":
                continue
            try:
                u = self.gpu.util()
                if u >= self.guard and self.state == "down":
                    self.go_up(f"self: the GPU busy {u} %")
            except NvmlError as e:
                self.errors += 1
                if self.errors % 40 == 1:
                    print(f"k31_clockd: {e}", file=sys.stderr, flush=True)


def serve(d, args):
    allow = set(a for a in args.allow.split(",") if a) | {"127.0.0.1"}

    class H(socketserver.StreamRequestHandler):
        timeout = 3

        def handle(self):
            if self.client_address[0] not in allow:
                return
            try:
                line = self.rfile.readline(64).decode("ascii", "replace").strip()
            except (OSError, socket.timeout):
                return
            t0 = time.time()
            try:
                if line == "up":
                    ms = d.go_up("asked")
                    r = {"ok": True, "lock_ms": ms}
                elif line == "down":
                    ms, why = d.go_down("asked")
                    r = {"ok": ms is not None, "lock_ms": ms, "why": why}
                elif line == "state":
                    r = {"ok": True}
                elif line == "log":
                    r = {"ok": True, "log": list(d.ev)}
                elif args.fake and line in ("fake busy", "fake idle"):
                    d.gpu.busy = 90 if line == "fake busy" else 0
                    r = {"ok": True}
                else:
                    r = {"ok": False, "why": "up | down | state | log"}
            except NvmlError as e:
                r = {"ok": False, "why": str(e)}
                print(f"k31_clockd: {line}: {e}", file=sys.stderr, flush=True)
            r.update(d.view())
            r["ms"] = round((time.time() - t0) * 1000, 2)
            try:
                self.wfile.write((json.dumps(r) + "\n").encode())
            except OSError:
                pass

    class S(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    return S((args.bind, args.port), H)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--allow", default="", help="the addresses that may ask (the head's), comma separated; 127.0.0.1 always")
    ap.add_argument("--up", type=pair, default=None, help="LO,HI MHz while it works (the fleet's cap) or reset (no lock)")
    ap.add_argument("--down", type=pair, default=(300, 300), help="LO,HI MHz while no inference runs")
    ap.add_argument("--guard", type=int, default=10, help="down refused, and up by itself while down, at this GPU utilization %%")
    ap.add_argument("--fake", action="store_true", help="no GPU (tests)")
    args = ap.parse_args()
    gpu = Fake(args.up) if args.fake else Nvml()
    d = Daemon(gpu, args.up, args.down, args.guard)
    try:      # a daemon that died while down: the clock up first
        if not args.fake and open(STATE_FILE).read().strip() == "down":
            d._apply_up()
            d.note("up (start: the last daemon left it down)")
    except OSError:
        pass
    d.save()
    srv = serve(d, args)

    def stop(*_):
        was = d.state
        try:
            if was == "down":
                d.go_up("stop")
            print(f"k31_clockd: stop ({'the clock up' if was == 'down' else 'it was up'})", file=sys.stderr, flush=True)
        finally:
            threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=d.watch, daemon=True).start()
    d.note(f"start: up {args.up or 'reset'}, down {args.down}, guard {args.guard} %, port {args.port}")
    srv.serve_forever()
    srv.server_close()


if __name__ == "__main__":
    main()
