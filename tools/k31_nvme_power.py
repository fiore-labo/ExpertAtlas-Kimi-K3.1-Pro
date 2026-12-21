#!/usr/bin/env python3
"""Switch local NVMe Autonomous Power State Transition (APST) mode on engine start/stop.

Modes:
  extend   Engine running mode: keep APST enabled with extended idle timers
           (5000 ms -> shallow sleep PS, 60000 ms -> deep sleep PS) so background
           LiveMix / ARQ O_DIRECT reads never hit mid-inference wakeup latency while
           still allowing idle power saving between conversations.
  off      Disable APST completely (pm_qos_latency_tolerance_us = 0, constant PS0).
  restore  Engine stopped mode: restore the Linux kernel default power-saving APST
           table via sysfs pm_qos_latency_tolerance_us.
  show     Print current APST state and idle timers for every local NVMe controller.
"""
import ctypes
import fcntl
import os
import re
import struct
import subprocess
import sys

NVME_IOCTL_ADMIN_CMD = 0xC0484E41
STATE_DIR = "/run/k31"


class NvmeAdminCmd(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_ubyte),
        ("flags", ctypes.c_ubyte),
        ("rsvd1", ctypes.c_uint16),
        ("nsid", ctypes.c_uint32),
        ("cdw2", ctypes.c_uint32),
        ("cdw3", ctypes.c_uint32),
        ("metadata", ctypes.c_uint64),
        ("addr", ctypes.c_uint64),
        ("metadata_len", ctypes.c_uint32),
        ("data_len", ctypes.c_uint32),
        ("cdw10", ctypes.c_uint32),
        ("cdw11", ctypes.c_uint32),
        ("cdw12", ctypes.c_uint32),
        ("cdw13", ctypes.c_uint32),
        ("cdw14", ctypes.c_uint32),
        ("cdw15", ctypes.c_uint32),
        ("timeout_ms", ctypes.c_uint32),
        ("result", ctypes.c_uint32),
    ]


def list_controllers():
    base = "/sys/class/nvme"
    if not os.path.isdir(base):
        return []
    out = []
    for name in sorted(os.listdir(base)):
        if re.fullmatch(r"nvme[0-9]+", name) and os.path.exists(f"/dev/{name}"):
            out.append(name)
    return out


def read_text(path):
    try:
        with open(path, "r") as fp:
            return fp.read().strip()
    except OSError:
        return ""


def write_text(path, val):
    with open(path, "w") as fp:
        fp.write(str(val).strip() + "\n")


def get_apst(dev):
    buf = (ctypes.c_ubyte * 256)()
    cmd = NvmeAdminCmd(
        opcode=0x0A,
        addr=ctypes.addressof(buf),
        data_len=256,
        cdw10=0x0C,
        timeout_ms=5000,
    )
    fd = os.open(dev, os.O_RDONLY)
    try:
        fcntl.ioctl(fd, NVME_IOCTL_ADMIN_CMD, cmd)
    finally:
        os.close(fd)
    raw_entries = struct.unpack("<32Q", bytes(buf))
    entries = [((e >> 8) & 0xFFFFFF, (e >> 3) & 0x1F) for e in raw_entries]
    return int(cmd.result & 1), entries


def set_apst(dev, enable, entries32):
    raw = struct.pack("<32Q", *entries32)
    if ctypes.sizeof(NvmeAdminCmd) == 72:
        try:
            buf = (ctypes.c_ubyte * 256).from_buffer_copy(raw)
            cmd = NvmeAdminCmd(
                opcode=0x09,
                addr=ctypes.addressof(buf),
                data_len=256,
                cdw10=0x0C,
                cdw11=(1 if enable else 0),
                timeout_ms=5000,
            )
            fd = os.open(dev, os.O_RDONLY)
            try:
                fcntl.ioctl(fd, NVME_IOCTL_ADMIN_CMD, cmd)
                return
            finally:
                os.close(fd)
        except OSError:
            pass
    tmp = os.path.join(STATE_DIR, f".apst-{os.getpid()}.bin")
    with open(tmp, "wb") as fp:
        fp.write(raw)
    try:
        subprocess.run(
            ["nvme", "set-feature", dev, "-f", "0x0c", f"--value={1 if enable else 0}", "--data-len=256", "-d", tmp],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def save_orig_qos(ctrl, qos_path):
    os.makedirs(STATE_DIR, exist_ok=True)
    orig_f = os.path.join(STATE_DIR, f"nvme-pmqos-{ctrl}.orig")
    if os.path.isfile(orig_f):
        v = read_text(orig_f)
        if v and v != "0":
            return v
    cur = read_text(qos_path)
    orig = cur if (cur and cur.isdigit() and int(cur) > 0) else "100000"
    write_text(orig_f, orig)
    return orig


def discover_sleep_states(ctrl, dev, qos_path, orig_q):
    itps_f = os.path.join(STATE_DIR, f"nvme-itps-{ctrl}.orig")
    cached = read_text(itps_f)
    if cached:
        pts = [int(x) for x in cached.split(",") if x.isdigit() and int(x) > 0]
        if pts:
            return pts
    pts = []
    try:
        _, entries = get_apst(dev)
        pts = sorted({ps for itpt, ps in entries if itpt > 0 and ps > 0})
    except OSError:
        pts = []
    if not pts and os.path.isfile(qos_path):
        try:
            write_text(qos_path, "0")
            write_text(qos_path, orig_q)
            _, entries = get_apst(dev)
            pts = sorted({ps for itpt, ps in entries if itpt > 0 and ps > 0})
        except OSError:
            pts = []
    if not pts:
        pts = [3, 4]
    try:
        write_text(itps_f, ",".join(map(str, pts)))
    except OSError:
        pass
    return pts


def fmt_controller(ctrl):
    dev = f"/dev/{ctrl}"
    qos = read_text(f"/sys/class/nvme/{ctrl}/power/pm_qos_latency_tolerance_us") or "-"
    try:
        en, entries = get_apst(dev)
        active = []
        for itpt, ps in entries:
            if itpt > 0:
                tag = f"{itpt}ms->PS{ps}"
                if tag not in active:
                    active.append(tag)
        return f"{ctrl}(apst={en},qos={qos}us,{','.join(active) if active else 'none'})"
    except OSError as ex:
        return f"{ctrl}(qos={qos}us,err={ex.errno})"


def main():
    mode = (sys.argv[1] if len(sys.argv) > 1 else "show").strip().lower()
    if mode not in ("extend", "off", "restore", "show", "os"):
        print(f"bad mode: {mode}", file=sys.stderr)
        return 2
    ctrls = list_controllers()
    if not ctrls or mode == "os":
        print("ok none" if not ctrls else "ok os")
        return 0
    for ctrl in ctrls:
        dev = f"/dev/{ctrl}"
        qos_path = f"/sys/class/nvme/{ctrl}/power/pm_qos_latency_tolerance_us"
        if mode == "extend":
            orig_q = save_orig_qos(ctrl, qos_path)
            if os.path.isfile(qos_path) and read_text(qos_path) == "0":
                write_text(qos_path, orig_q)
            pts = discover_sleep_states(ctrl, dev, qos_path, orig_q)
            ps_sh = pts[0]
            ps_dp = pts[-1] if len(pts) >= 2 else None
            vals = [0] * 32
            for idx in range(min(ps_sh, 31)):
                vals[idx] = (5000 << 8) | (ps_sh << 3)
            if ps_dp is not None and ps_dp > ps_sh and ps_sh < 32:
                vals[ps_sh] = (60000 << 8) | (ps_dp << 3)
            set_apst(dev, True, vals)
        elif mode == "off":
            save_orig_qos(ctrl, qos_path)
            if os.path.isfile(qos_path):
                write_text(qos_path, "0")
            else:
                set_apst(dev, False, [0] * 32)
        elif mode == "restore":
            orig_f = os.path.join(STATE_DIR, f"nvme-pmqos-{ctrl}.orig")
            orig_q = read_text(orig_f)
            if not (orig_q and orig_q.isdigit() and int(orig_q) > 0):
                cur_q = read_text(qos_path)
                orig_q = cur_q if (cur_q and cur_q.isdigit() and int(cur_q) > 0) else "100000"
            if os.path.isfile(qos_path):
                write_text(qos_path, "0")
                write_text(qos_path, orig_q)
            try:
                if os.path.isfile(orig_f):
                    os.unlink(orig_f)
            except OSError:
                pass
    print("ok " + " ".join(fmt_controller(c) for c in ctrls))
    return 0


if __name__ == "__main__":
    sys.exit(main())
