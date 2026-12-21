# k31_cores_live.py MODE:
# run on a node (k31ctl.sh cores: ssh NODE python3 - MODE < this). Moves the running engine's (k31-run) or Pendant
# daemon's (k31-pexd) threads to the cores of MODE, where the binary would have put them at its start (host/cores.cpp),
# without a restart:
#   a725  the container's cpuset = the A725 cores; the link proxies (the threads pinned to one core) on the two highest
#         A725 cores (RoCE the highest, PEX the next: k31_cores_proxy's list), every other thread on the other A725 cores
#         (K31_PROXY_EXCL=1);
#   os    the cpuset = every core; the proxies on the two highest-index fastest cores (RoCE, then PEX: the rule of
#         host/roce.cpp / host/pexlink.cpp without K31_ENGINE_CORES; GB10: X925 19 and 18), the other threads on every core.
# A proxy is told by its core (RoCE's or PEX's place in either mode), else by rank (the higher core RoCE). The cpuset
# widens before the threads move (os) and narrows after (a725). Prints one line "ok MODE ..." or "ng WHY" (exit 1).
# Host side only: /proc, /sys, docker (the containers run as this user, so their threads take sched_setaffinity).
import os, subprocess, sys

def ng(why):
    print("ng " + why)
    sys.exit(1)

mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode not in ("a725", "os", "show"):      # show: where the threads are, nothing moved
    ng("mode: a725, os or show")
kind, cpu = {}, None
for line in open("/proc/cpuinfo"):
    if line.startswith("processor"):
        cpu = int(line.split(":")[1])
    elif line.startswith("CPU part") and cpu is not None:
        kind[cpu] = line.split(":")[1].strip()
online = sorted(kind)
freq = {}
for c in online:
    try:
        freq[c] = int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq").read())
    except (OSError, ValueError):
        freq[c] = 0
a725 = sorted(c for c in online if kind[c] == "0xd87")
fast = sorted((c for c in online if freq[c] == max(freq.values())), reverse=True)
if len(a725) < 4 or len(fast) < 2:
    ng(f"cores: {len(a725)} A725, {len(fast)} fastest")
PLACE = {"a725": (a725[-1], a725[-2]), "os": (fast[0], fast[1])}      # (RoCE, PEX)
roce_to, pex_to = PLACE["a725" if mode == "show" else mode]
general = set(online) if mode == "os" else set(a725) - {roce_to, pex_to}
cpuset = online if mode == "os" else a725
def lst(s):      # 0-4,10-14
    s, out, i = sorted(s), [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if i == j else f"{s[i]}-{s[j]}")
        i = j + 1
    return ",".join(out)

def parse(t):      # docker's cpuset string -> set
    out = set()
    for part in filter(None, t.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out

def docker(*a):
    return subprocess.run(["docker", *a], capture_output=True, text=True, timeout=20)

name = None
for cand in ("k31-run", "k31-pexd"):
    if docker("ps", "-q", "--filter", f"name=^{cand}$").stdout.strip():
        name = cand
        break
if name is None:
    ng("no k31-run / k31-pexd running")
top = docker("top", name, "-eo", "pid")
pids = [int(p) for p in top.stdout.split()[1:] if p.isdigit()]
if not pids:
    ng(f"{name}: no processes ({top.stderr.strip()[:80]})")

def threads():
    out = []
    for p in pids:
        try:
            tids = os.listdir(f"/proc/{p}/task")
        except OSError:
            continue
        for t in tids:
            try:
                out.append((int(t), os.sched_getaffinity(int(t))))
            except OSError:
                pass
    return out

def setcpus(cs):
    r = docker("update", "--cpuset-cpus", cs, name)
    if r.returncode:
        ng(f"{name}: docker update --cpuset-cpus {cs}: {r.stderr.strip()[:120]}")

if mode == "show":
    ts = threads()
    cs = docker("inspect", name, "--format", "{{.HostConfig.CpusetCpus}}").stdout.strip() or "all"
    masks = {}
    for _, a in ts:
        masks[lst(a)] = masks.get(lst(a), 0) + 1
    now = "a725" if cs != "all" and parse(cs) <= set(a725) else "os"
    print(f"ok show {name} cpuset {lst(parse(cs)) if cs != 'all' else cs} ({now}), {len(ts)} threads: " + "; ".join(f"{m} x{n}" for m, n in sorted(masks.items(), key=lambda x: -x[1])))
    sys.exit(0)
if mode == "os":
    setcpus(lst(cpuset))
ts = threads()
single = sorted({next(iter(a)) for _, a in ts if len(a) == 1}, reverse=True)
role = {}
for c in single:
    if c in (PLACE["a725"][0], PLACE["os"][0]):
        role[c] = "roce"
    elif c in (PLACE["a725"][1], PLACE["os"][1]):
        role[c] = "pex"
left = [c for c in single if c not in role]
for c in left:      # one core of no known place: by rank, RoCE first
    role[c] = "roce" if "roce" not in role.values() else "pex" if "pex" not in role.values() else None
    if role[c] is None:
        ng(f"{name}: more than two threads pinned to one core: {single}")
moved, prox = 0, []
for tid, a in ts:
    if len(a) == 1:
        c = next(iter(a))
        want = {roce_to} if role[c] == "roce" else {pex_to}
        if want != a:
            prox.append(f"{role[c]} {c}->{next(iter(want))}")
    else:
        want = general
    if want != a:
        try:
            os.sched_setaffinity(tid, want)
            moved += 1
        except ProcessLookupError:
            pass
        except OSError as e:
            ng(f"{name}: thread {tid} to {lst(want)}: {e}")
if mode == "a725":
    setcpus(lst(cpuset))
bad = [tid for tid, a in threads() if not a <= set(cpuset)]
if bad:
    ng(f"{name}: {len(bad)} threads outside {lst(cpuset)}")
print(f"ok {mode} {name} cpuset {lst(cpuset)}, {len(ts)} threads ({moved} moved), proxies "
      + (", ".join(sorted(set(prox))) or "in place") + f", others on {lst(general)}")
