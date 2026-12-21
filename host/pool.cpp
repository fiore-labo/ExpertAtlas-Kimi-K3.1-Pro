// pool.cpp: the pool cache's planner, see pool.h. Host code of rank 0 only; the other ranks execute the
// plans it sends (serve.cpp). Expert Atlas's rules (plan.zig) where they carry over: the lowest free page first, the
// slot cap before the LRU walk, tail blocks first, a referenced block is never written (a shared partial block is
// made private before the job writes into it).
// the points (pool.h top, K31_POOL_POINTS): a slot's states are its own points (pool_slot.own, by role)
// and the shared points on its tokens (pool_slot.sh); every reference holds one count of the buffer's refs.
#include "pool.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>

static size_t common_len(const std::vector<int32_t>& a, const int32_t* b, size_t nb) {
    size_t k = 0;
    while (k < a.size() && k < nb && a[k] == b[k]) k++;
    return k;
}
static int nblk(const k31_pool* P, int rows) { return rows <= 0 ? 0 : (rows + P->bp - 1) / P->bp; }
static int slot_index(const k31_pool* P, int id) {
    for (size_t i = 0; i < P->slots.size(); i++) if (P->slots[i].id == id) return (int)i;
    return -1;
}
static int free_pages(const k31_pool* P) { int f = 0; for (int r : P->ref) f += r == 0; return f; }
static int alloc_page(k31_pool* P) {          // the lowest free page
    for (int i = 0; i < P->np; i++) if (P->ref[i] == 0) { P->ref[i] = 1; return i; }
    return -1;
}
static void snap_unref(k31_pool* P, int b) {
    if (b < 0) return;
    pool_snapbuf& s = P->snaps[b];
    if (--s.refs <= 0) { s.refs = 0; s.pos = 0; s.pin = 0; s.toks.clear(); }
}
int pool_busy(const k31_pool* P) { int n = 0; for (const pool_slot& s : P->slots) n += s.busy != 0; return n; }
static bool slot_has(const pool_slot& s, int b) {
    for (int k = 0; k < PT_NOWN; k++) if (s.own[k] == b) return true;
    for (int x : s.sh) if (x == b) return true;
    return false;
}
static bool sh_has(const pool_slot& s, int b) { for (int x : s.sh) if (x == b) return true; return false; }
static bool has_points(const pool_slot& s) {
    for (int k = 0; k < PT_NOWN; k++) if (s.own[k] >= 0) return true;
    return !s.sh.empty();
}
// a buffer a running job still writes (its saves during its prefill) or reads, or reserved for an end state
static bool snap_pinned(const k31_pool* P, int b) {
    if (P->snaps[b].pin) return true;
    for (const pool_slot& s : P->slots) if (s.busy && slot_has(s, b)) return true;
    return false;
}
static void slot_drop_own(k31_pool* P, pool_slot& s, int k) { snap_unref(P, s.own[k]); s.own[k] = -1; }
static void slot_add_sh(k31_pool* P, pool_slot& s, int b) {      // a shared point, kept in ascending positions
    if (b < 0 || sh_has(s, b)) return;
    size_t i = 0;
    while (i < s.sh.size() && P->snaps[s.sh[i]].pos <= P->snaps[b].pos) i++;
    s.sh.insert(s.sh.begin() + i, b);
    P->snaps[b].refs++;
}
// drop the points past rows (keep: a buffer that stays whatever its position, -1 none)
static void slot_drop_past(k31_pool* P, pool_slot& s, int rows, int keep) {
    for (int k = 0; k < PT_NOWN; k++)
        if (s.own[k] >= 0 && s.own[k] != keep && P->snaps[s.own[k]].pos > rows) slot_drop_own(P, s, k);
    for (size_t i = s.sh.size(); i-- > 0;)
        if (s.sh[i] != keep && P->snaps[s.sh[i]].pos > rows) { snap_unref(P, s.sh[i]); s.sh.erase(s.sh.begin() + i); }
}
static void slot_forget(k31_pool* P, int b) {      // a reused buffer: every slot loses it (its counts are reset by the caller)
    for (pool_slot& s : P->slots) {
        for (int k = 0; k < PT_NOWN; k++) if (s.own[k] == b) s.own[k] = -1;
        for (size_t i = s.sh.size(); i-- > 0;) if (s.sh[i] == b) s.sh.erase(s.sh.begin() + i);
    }
}
// (points) what a buffer is worth keeping: class 0 = only extra points (S1, request start, backup, next) of idle
// sessions, 1 = a tail or a shared point, or any point at its session's end (a request start where the reply stopped at
// once: the engine left it without a tail of its own); its time = the latest use of it or of a session
// on it (a shared point lives as long as the most recently used session on it: the harness's preamble is not dropped
// for an old session's tail; an extra point goes with its session's age, which the agent-day comparison chose)
static int snap_class(const k31_pool* P, int b, uint64_t* t) {
    int c = 0; *t = P->snaps[b].tick;
    for (const pool_slot& s : P->slots) {
        if (!slot_has(s, b)) continue;
        if (s.tick > *t) *t = s.tick;
        if (s.own[PT_TAIL] == b || sh_has(s, b) || P->snaps[b].pos == (int)s.seq.size()) c = 1;
    }
    return c;
}
// a snapshot buffer: a free one, else one not in keep[] nor pinned: the least recently used one (points: the least
// valuable class first, then the least recently used); its slots lose it
static int snap_alloc(k31_pool* P, const int* keep, int nkeep) {
    for (int b = 0; b < P->nsnap; b++) if (P->snaps[b].refs == 0) { P->snaps[b].saved = 1; return b; }
    int best = -1, bc = 0;
    uint64_t bt = 0;
    for (int b = 0; b < P->nsnap; b++) {
        bool k = false; for (int i = 0; i < nkeep; i++) k |= keep[i] == b;
        if (k || snap_pinned(P, b)) continue;
        uint64_t t = P->snaps[b].tick;
        const int c = P->points ? snap_class(P, b, &t) : 0;
        if (best < 0 || c < bc || (c == bc && t < bt)) { best = b; bc = c; bt = t; }
    }
    if (best < 0) return -1;
    P->st.evicted_points++;
    slot_forget(P, best);
    P->snaps[best].refs = 0; P->snaps[best].pos = 0; P->snaps[best].pin = 0; P->snaps[best].toks.clear(); P->snaps[best].saved = 1;
    return best;
}
static void slot_release(k31_pool* P, int idx) {
    pool_slot& s = P->slots[idx];
    for (int pg : s.blocks) if (pg >= 0 && P->ref[pg] > 0) P->ref[pg]--;
    for (int k = 0; k < PT_NOWN; k++) slot_drop_own(P, s, k);
    for (int b : s.sh) snap_unref(P, b);
    s.sh.clear();
    if (P->live_slot == s.id) P->live_slot = -1;
    P->slots.erase(P->slots.begin() + idx);
}
// keep the first nb blocks of a slot: its rows past them are gone (seq, prompt end, points, the live state)
static void slot_shrink(k31_pool* P, pool_slot& s, int nb) {
    while ((int)s.blocks.size() > nb) { const int pg = s.blocks.back(); if (pg >= 0 && P->ref[pg] > 0) P->ref[pg]--; s.blocks.pop_back(); }
    const size_t rows = (size_t)nb * P->bp;
    if (s.seq.size() > rows) s.seq.resize(rows);
    if (s.prompt_end > (int)s.seq.size()) s.prompt_end = (int)s.seq.size();
    slot_drop_past(P, s, (int)s.seq.size(), -1);
    if (P->live_slot == s.id && P->live_pos > (int)s.seq.size()) P->live_slot = -1;
}
// (points) a request start the slot leaves: kept as "next" while the backup ages (it is 15 % or more before the tail t),
// and "next" becomes the backup once it is 10 % or more before the tail; the backup it replaces is released
static void backup_step(k31_pool* P, pool_slot& x, int r, int t) {
    if (r >= 0) {
        if (x.own[PT_NEXT] < 0 && (x.own[PT_BACKUP] < 0 || P->snaps[x.own[PT_BACKUP]].pos * 100L < 85L * t)) x.own[PT_NEXT] = r;
        else snap_unref(P, r);
    }
    if (x.own[PT_NEXT] >= 0 && P->snaps[x.own[PT_NEXT]].pos * 10L <= 9L * t) {
        slot_drop_own(P, x, PT_BACKUP);
        x.own[PT_BACKUP] = x.own[PT_NEXT]; x.own[PT_NEXT] = -1;
    }
}
static void slot_init(pool_slot& x, int id, uint64_t tick) {
    x.id = id; x.tick = tick; x.busy = 0; x.prompt_end = 0;
    for (int k = 0; k < PT_NOWN; k++) x.own[k] = -1;
    x.seq.clear(); x.blocks.clear(); x.sh.clear();
}

void pool_init(k31_pool* P, int np, int bp, int cmax, int max_slots, int nsnap) {
    P->np = np; P->bp = bp; P->cmax = cmax; P->max_slots = max_slots < 1 ? 1 : max_slots; P->nsnap = nsnap; P->tail = 17;
    P->edit = getenv("K31_POOL_EDIT") ? atoi(getenv("K31_POOL_EDIT")) > 0 : 0;
    P->points = getenv("K31_POOL_POINTS") ? atoi(getenv("K31_POOL_POINTS")) > 0 : 1;      // the points, on by default
    P->bmin = 1024; P->bgap = 2048;
    P->clock = 0; P->next_id = 1; P->live_slot = -1; P->live_pos = 0;
    P->ref.assign((size_t)np, 0);
    P->slots.clear();
    P->snaps.assign((size_t)(nsnap > 0 ? nsnap : 0), pool_snapbuf{0, 0, 0, 0, {}, 1});
    memset(&P->st, 0, sizeof P->st);
    P->log.clear();
}

int pool_plan_job(k31_pool* P, const int32_t* ids, int n, int max_tokens, int pre, int cold, pool_plan* out) {
    pool_plan& pl = *out;
    pl.action = POOL_NEW; pl.slot = -1; pl.start = 0; pl.src_slot = -1; pl.load = POOL_LOAD_COLD; pl.save_live = -1; pl.save_live_pos = 0;
    pl.ncopy = 0; pl.dense = 0; pl.nsave = 0; pl.branch_buf = -1; pl.tbl.clear();
    if (n < 1 || n + 1 > P->cmax) return -1;
    P->clock++; P->st.plans++; P->st.prompt_tokens += n;
    const int nm1 = n - 1;
    pl.write_hi = std::min(n + std::max(max_tokens, 0) + 8, P->cmax);
    pl.prompt_n = n;
    if (nblk(P, pl.write_hi) > P->np) return -1;

    // 1. the best resume point: the engine's live state, or a saved point of a slot whose rows match up to it (points:
    // a running slot's saved points too). hb: the deepest place where the prompt leaves a slot before its end (a branch)
    int bi = -1, bq = 0, bload = POOL_LOAD_COLD, brole = -1, hb = 0, hany = 0;
    uint64_t btick = 0;
    std::vector<int> hs(P->slots.size(), 0);
    const bool live_ok = pool_busy(P) == 0;      // with jobs running the engine's registers are theirs, not the live slot's
    if (!cold) {
        for (size_t i = 0; i < P->slots.size(); i++) {
            const pool_slot& s = P->slots[i];
            if (s.busy && !P->points) continue;
            const int h = (int)common_len(s.seq, ids, (size_t)n), lim = std::min(h, nm1);
            hs[i] = h; hany = std::max(hany, h);
            if (h < (int)s.seq.size()) hb = std::max(hb, h);
            auto consider = [&](int cq, int cl, int cr) {
                if (cq <= 0) return;
                const bool better = cq > bq || (cq == bq && bi >= 0 && ((cl == POOL_LOAD_LIVE && bload != POOL_LOAD_LIVE) || s.tick > btick));
                if (bi < 0 || better) { bi = (int)i; bq = cq; bload = cl; btick = s.tick; brole = cr; }
            };
            if (!s.busy && live_ok && P->live_slot == s.id && P->live_pos <= lim && P->live_pos <= (int)s.seq.size()) consider(P->live_pos, POOL_LOAD_LIVE, 6);
            for (int k = 0; k < PT_NOWN + (int)s.sh.size(); k++) {
                const int b = k < PT_NOWN ? s.own[k] : s.sh[(size_t)(k - PT_NOWN)];
                if (b < 0) continue;
                const int q = P->snaps[b].pos;
                if (q <= lim && q <= (int)s.seq.size() && P->snaps[b].saved) consider(q, b, k < PT_NOWN ? k : 5);
            }
        }
    } else P->st.cold++;

    // the log entry (the source as it is now)
    pool_logent le; memset(&le, 0, sizeof le);
    le.seq = P->st.plans; le.prompt = n; le.kind = PK_NEW; le.role = -1; le.src = -1; le.match = hany;
    if (bi >= 0) {
        const pool_slot& s = P->slots[bi];
        le.src = s.id; le.role = brole; le.start = bq; le.match = hs[bi]; le.tail = (int)s.seq.size();
        le.kind = bq >= le.tail || brole == PT_TAIL || brole == 6 ? PK_CONTINUE : brole == 5 ? PK_DEEP : PK_SHALLOW;
        le.miss = le.kind == PK_CONTINUE ? 0 : std::max(0, std::min(le.match, le.tail) - bq);
    } else le.miss = hany;      // rows in the cache but no point to resume from
    // 2. the action (a running slot is never continued: its rows are shared into a new slot)
    int xi = -1;      // index of the job's slot
    if (bi >= 0) {
        const pool_slot& s = P->slots[bi];
        pl.action = !s.busy && bq >= s.prompt_end - 1 - P->tail ? POOL_CONTINUE : POOL_SHARE;
        pl.start = bq; pl.load = bload; pl.src_slot = s.id;
    }
    // 3. the slot cap (a new slot is needed): drop the least recently used slots (never the source)
    if (pl.action != POOL_CONTINUE) {
        while ((int)P->slots.size() >= P->max_slots) {
            int v = -1;
            for (size_t i = 0; i < P->slots.size(); i++) {
                if (P->slots[i].busy || P->slots[i].id == pl.src_slot) continue;
                if (v < 0 || P->slots[i].tick < P->slots[v].tick) v = (int)i;
            }
            if (v < 0) break;
            slot_release(P, v); P->st.evicted_slots++;
        }
    }
    // the slot the engine leaves: keep its live state (S2, its tail) unless it already has a point there
    const int src_i = pl.src_slot >= 0 ? slot_index(P, pl.src_slot) : -1;
    const bool leaves = live_ok && P->live_slot >= 0 && !(pl.action == POOL_CONTINUE && pl.src_slot == P->live_slot);
    if (leaves && P->nsnap > 0) {
        const int li = slot_index(P, P->live_slot);
        if (li >= 0) {
            pool_slot& ls = P->slots[li];
            bool have = false;
            for (int k = 0; k < PT_NOWN; k++) have |= ls.own[k] >= 0 && P->snaps[ls.own[k]].pos == P->live_pos;
            for (int b : ls.sh) have |= P->snaps[b].pos == P->live_pos;
            if (!have) {
                const int keep[1] = {pl.load};
                const int b = snap_alloc(P, keep, 1);
                if (b >= 0) {
                    slot_drop_own(P, ls, PT_TAIL);
                    P->snaps[b].pos = P->live_pos; P->snaps[b].refs = 1; P->snaps[b].tick = P->clock; P->snaps[b].toks.clear();
                    ls.own[PT_TAIL] = b; pl.save_live = b; pl.save_live_pos = P->live_pos;
                }
            }
        }
    }
    if (pl.load >= 0) P->snaps[pl.load].tick = P->clock;

    // 4. the job's slot and its first blocks
    const int q = pl.start, full = q / P->bp, nq = nblk(P, q), need_tot = nblk(P, pl.write_hi);
    int copy_from = -1;           // the physical page whose rows [full bp, q) the private partial block copies
    if (pl.action == POOL_CONTINUE) {
        xi = slot_index(P, pl.src_slot);
        pool_slot& x = P->slots[xi];
        x.seq.resize((size_t)q);
        slot_drop_past(P, x, q, pl.load);
        while ((int)x.blocks.size() > nq) { const int pg = x.blocks.back(); if (P->ref[pg] > 0) P->ref[pg]--; x.blocks.pop_back(); }
        if (q % P->bp && (int)x.blocks.size() == nq && P->ref[x.blocks[nq - 1]] > 1) {     // a shared partial block
            copy_from = x.blocks[nq - 1]; P->ref[copy_from]--; x.blocks.pop_back();
        }
        P->st.continued++;
    } else {
        pool_slot x; slot_init(x, P->next_id++, P->clock);
        if (pl.action == POOL_SHARE) {
            pool_slot& s = P->slots[src_i];
            for (int b = 0; b < full; b++) { x.blocks.push_back(s.blocks[b]); P->ref[s.blocks[b]]++; }
            if (q % P->bp) copy_from = s.blocks[full];
            x.seq.assign(ids, ids + q);
            for (int b : s.sh) if (P->snaps[b].pos <= q && P->snaps[b].saved) slot_add_sh(P, x, b);
            P->st.shared++;
        } else P->st.created++;
        P->slots.push_back(x);
        xi = (int)P->slots.size() - 1;
    }
    P->st.reused_tokens += q;
    // 5. pages: evict (LRU slots, tail blocks first) until the job's blocks fit, then allocate
    const int x_id = P->slots[xi].id;
    int need = need_tot - (int)P->slots[xi].blocks.size();
    // copy_from must survive the eviction walk (a reference while the plan holds it); so must the buffer to load (its
    // source may be shrunk past it), until the end of the plan
    if (copy_from >= 0) P->ref[copy_from]++;
    if (pl.load >= 0) P->snaps[pl.load].refs++;
    while (free_pages(P) < need) {
        int v = -1;
        for (size_t i = 0; i < P->slots.size(); i++) {
            const pool_slot& s = P->slots[i];
            if (s.busy || s.id == x_id || s.blocks.empty()) continue;
            if (v < 0 || s.tick < P->slots[v].tick) v = (int)i;
        }
        if (v < 0) break;
        pool_slot& vs = P->slots[v];
        slot_shrink(P, vs, (int)vs.blocks.size() - 1); P->st.evicted_blocks++;
        // a slot without any state to resume from holds rows nobody can use: all of it goes
        const bool stateless = !has_points(vs) && P->live_slot != vs.id;
        if (vs.blocks.empty() || stateless) { slot_release(P, v); P->st.evicted_slots++; }
    }
    xi = slot_index(P, x_id);
    if (free_pages(P) < need) {
        // a new slot goes; a continued one keeps only the rows its blocks hold
        if (copy_from >= 0) P->ref[copy_from]--;
        if (pl.action == POOL_CONTINUE) slot_shrink(P, P->slots[xi], (int)P->slots[xi].blocks.size());
        else slot_release(P, xi);
        if (pl.load >= 0) snap_unref(P, pl.load);
        // the live state's save is not done either: its tail buffer, unwritten, goes (the engine still
        // holds the live state; the slot had no tail of its own while live, pool_commit)
        if (pl.save_live >= 0) {
            const int li = slot_index(P, P->live_slot);
            if (li >= 0 && P->slots[li].own[PT_TAIL] == pl.save_live) slot_drop_own(P, P->slots[li], PT_TAIL);
            pl.save_live = -1;
        }
        return -1;
    }
    pool_slot& x = P->slots[xi];
    if (copy_from >= 0) {
        const int dst = alloc_page(P);
        pl.copy_src[0] = copy_from; pl.copy_dst[0] = dst; pl.ncopy = 1;
        P->ref[copy_from]--;
        x.blocks.push_back(dst);
    }
    while ((int)x.blocks.size() < need_tot) x.blocks.push_back(alloc_page(P));
    pl.tbl = x.blocks;
    pl.slot = x.id;
    x.tick = P->clock; x.busy = 1;

    // 6. the points to save during the prefill (each written by serve saves_at, then pool_snap_saved: until then never
    // resumed from): the request start (S3), the preamble (S0), the branch, S1 at the prompt - 1
    int keep[8] = {pl.load, pl.save_live, -1, -1, -1, -1, -1, -1}, nk = 2;
    auto plan_save = [&](int pos, int b) { pl.save_pos[pl.nsave] = pos; pl.save_buf[pl.nsave] = b; pl.nsave++; P->snaps[b].saved = 0; keep[nk++] = b; };
    // S3 (points: always; else with K31_POOL_EDIT=1): the state this job starts from, so that a job that replaces its
    // new part (an edited last message, an aborted reply, another follow-up of the same base) resumes here: a saved
    // state is referenced, the live one saved first. Points: the request start it replaces may become the backup
    if ((P->edit || P->points) && q > 0 && P->nsnap > 0 && pl.load != POOL_LOAD_COLD) {
        const int old = x.own[PT_START];
        if (pl.load >= 0) {
            if (old != pl.load) {
                x.own[PT_START] = pl.load; P->snaps[pl.load].refs++;
                if (P->points) backup_step(P, x, old, n); else snap_unref(P, old);
            }
        } else if (!(old >= 0 && P->snaps[old].pos == q)) {
            x.own[PT_START] = -1;
            if (P->points) backup_step(P, x, old, n); else snap_unref(P, old);
            const int b = snap_alloc(P, keep, nk);
            if (b >= 0) {
                P->snaps[b].pos = q; P->snaps[b].refs = 1; P->snaps[b].tick = P->clock; P->snaps[b].toks.clear();
                x.own[PT_START] = b;
                plan_save(q, b);
            }
        }
        if (x.own[PT_START] >= 0) keep[nk++] = x.own[PT_START];
    }
    // S0: the front's preamble (a shared point at a place the front knows)
    bool pre_at = false; for (int b : x.sh) pre_at |= P->snaps[b].pos == pre;
    if (pre >= 1024 && pre < nm1 && (P->points ? !pre_at : x.sh.empty())) {
        int same = -1;
        for (int b = 0; b < P->nsnap; b++) {
            const pool_snapbuf& sb = P->snaps[b];
            if (sb.refs > 0 && sb.saved && sb.pos == pre && (int)sb.toks.size() == pre && std::equal(sb.toks.begin(), sb.toks.end(), ids)) { same = b; break; }
        }
        if (same >= 0 && pre <= q) slot_add_sh(P, x, same);
        else if (pre > q && P->nsnap > 0 && !(P->points && same >= 0)) {      // (points: one written, the commit takes it)
            const int b = snap_alloc(P, keep, nk);
            if (b >= 0) {
                P->snaps[b].pos = pre; P->snaps[b].refs = 0; P->snaps[b].tick = P->clock; P->snaps[b].toks.assign(ids, ids + pre);
                slot_add_sh(P, x, b);
                plan_save(pre, b);
            }
        }
    }
    // (points) the branch: a shared point where the prompt leaves the deepest matching slot, unless one is there (saved
    // or being saved) or the resume position is close before it
    if (P->points && !cold && P->nsnap > 0 && hb >= P->bmin && hb < nm1 && hb >= q + P->bgap && hb != pre) {
        bool there = false;
        for (int b = 0; b < P->nsnap; b++) {
            const pool_snapbuf& sb = P->snaps[b];
            there |= sb.refs > 0 && sb.pos == hb && (int)sb.toks.size() == hb && std::equal(sb.toks.begin(), sb.toks.end(), ids);
        }
        if (!there) {
            const int b = snap_alloc(P, keep, nk);
            if (b >= 0) {
                P->snaps[b].pos = hb; P->snaps[b].refs = 0; P->snaps[b].tick = P->clock; P->snaps[b].toks.assign(ids, ids + hb);
                slot_add_sh(P, x, b);
                plan_save(hb, b);
                pl.branch_buf = b; P->st.branches++;
            }
        }
    }
    if (P->edit && P->nsnap > 0) {      // S1 (K31_POOL_EDIT=1): a regenerated prompt resumes at its prompt - 1
        slot_drop_own(P, x, PT_PROMPT);
        const int b = snap_alloc(P, keep, nk);
        if (b >= 0) {
            P->snaps[b].pos = nm1; P->snaps[b].refs = 1; P->snaps[b].tick = P->clock; P->snaps[b].toks.clear();
            x.own[PT_PROMPT] = b;
            plan_save(nm1, b);
        }
    }
    // ascending positions (serve saves them in order); equal positions: one save would do, but both buffers are written
    for (int i = 1; i < pl.nsave; i++)
        for (int j = i; j > 0 && pl.save_pos[j - 1] > pl.save_pos[j]; j--) { std::swap(pl.save_pos[j - 1], pl.save_pos[j]); std::swap(pl.save_buf[j - 1], pl.save_buf[j]); }
    if (pl.load >= 0) snap_unref(P, pl.load);      // the plan's hold (step 5)
    // 7. the dense region: rebuilt unless the engine continues its own live sequence
    pl.dense = (q > 0 && !(pl.load == POOL_LOAD_LIVE && pl.action == POOL_CONTINUE && pl.src_slot == P->live_slot)) ? q : 0;
    if (pl.load == POOL_LOAD_COLD) pl.start = 0;
    // the log
    le.slot = pl.slot;
    if (le.kind == PK_SHALLOW) P->st.miss_shallow++;
    if (le.kind == PK_DEEP) P->st.miss_deep++;
    P->st.miss_tokens += le.miss;
    if (P->log.size() >= 32) P->log.erase(P->log.begin());
    P->log.push_back(le);
    return 0;
}

void pool_snap_saved(k31_pool* P, int slot, int b) {
    const int xi = slot_index(P, slot);
    if (b < 0 || b >= P->nsnap || xi < 0) return;
    if (slot_has(P->slots[xi], b)) P->snaps[b].saved = 1;
}
int pool_park_reserve(k31_pool* P) {
    if (P->nsnap <= 0) return -1;
    const int b = snap_alloc(P, 0, 0);
    if (b < 0) return -1;
    P->snaps[b].refs = 1; P->snaps[b].pos = 0; P->snaps[b].tick = P->clock; P->snaps[b].pin = 1; P->snaps[b].toks.clear();
    return b;
}

void pool_commit(k31_pool* P, const pool_plan* pl, const int32_t* fed, int nfed, int ok, int park) {
    const int xi = slot_index(P, pl->slot);
    if (!ok || xi < 0) {
        // (several jobs at once: the running ones lose their slots too; they finish without committing)
        while (!P->slots.empty()) slot_release(P, (int)P->slots.size() - 1);
        P->ref.assign((size_t)P->np, 0);
        for (pool_snapbuf& s : P->snaps) { s.refs = 0; s.pos = 0; s.pin = 0; s.toks.clear(); }
        P->live_slot = -1; P->live_pos = 0;
        return;
    }
    pool_slot& x = P->slots[xi];
    x.seq.assign(fed, fed + nfed);
    x.prompt_end = std::min(pl->prompt_n, nfed + 1);
    while ((int)x.blocks.size() > nblk(P, nfed)) { const int pg = x.blocks.back(); if (P->ref[pg] > 0) P->ref[pg]--; x.blocks.pop_back(); }
    if (x.own[PT_TAIL] >= 0) slot_drop_own(P, x, PT_TAIL);       // the live state supersedes it (saved again when the engine leaves)
    slot_drop_past(P, x, nfed, -1);      // the points a stopped job never reached
    // (points) the branch written: every other slot with those tokens references it
    const int b = pl->branch_buf;
    if (b >= 0 && sh_has(x, b) && P->snaps[b].saved) {
        const pool_snapbuf& sb = P->snaps[b];
        for (pool_slot& s : P->slots)
            if (s.id != x.id && !sh_has(s, b) && (int)s.seq.size() >= sb.pos && std::equal(sb.toks.begin(), sb.toks.end(), s.seq.begin())) slot_add_sh(P, s, b);
    }
    // (points) the written shared points on its tokens it does not reference yet: the preamble or a branch
    // another job placed, or wrote while this one ran (that job left it to this one: the branch was there)
    if (P->points)
        for (int c = 0; c < P->nsnap; c++) {
            const pool_snapbuf& sb = P->snaps[c];
            if (sb.refs > 0 && sb.saved && sb.pos > 0 && sb.pos <= nfed && (int)sb.toks.size() == sb.pos && !sh_has(x, c) &&
                std::equal(sb.toks.begin(), sb.toks.end(), x.seq.begin())) slot_add_sh(P, x, c);
        }
    x.busy = 0; x.tick = P->clock;
    if (park >= 0) {      // the end state saved into park: its S2; the engine holds no live state
        P->snaps[park].pos = nfed; P->snaps[park].pin = 0; P->snaps[park].tick = P->clock;
        x.own[PT_TAIL] = park;
        if (P->live_slot == x.id) P->live_slot = -1;
    } else if (pool_busy(P) > 0) {
        // no buffer for its end state while other jobs run (pool_park_reserve found every buffer in use by
        // them): the engine's registers are theirs, so the slot keeps no state at its end (the points before it stay)
        if (P->live_slot == x.id) P->live_slot = -1;
        P->st.park_fails++;
    } else { P->live_slot = x.id; P->live_pos = nfed; }
}

static const char* role_name(int r) {
    static const char* nm[] = {"prompt", "tail", "start", "backup", "next", "shared", "live"};
    return r >= 0 && r <= 6 ? nm[r] : "none";
}
std::string pool_json(const k31_pool* P) {
    std::string o;
    char b[512];
    int used = 0, shared = 0; for (int r : P->ref) { used += r > 0; shared += r > 1; }
    int snaps = 0; for (const pool_snapbuf& s : P->snaps) snaps += s.refs > 0;
    snprintf(b, sizeof b, "{\"block_positions\": %d, \"pages\": %d, \"free_pages\": %d, \"shared_pages\": %d, \"snapshots\": %d, \"snapshot_buffers\": %d, \"live\": %d, \"points_on\": %d, \"convs\": [",
             P->bp, P->np, P->np - used, shared, snaps, P->nsnap, P->live_slot, P->points);
    o += b;
    std::vector<int> ord(P->slots.size());
    for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
    std::sort(ord.begin(), ord.end(), [&](int a, int c) { return P->slots[a].tick > P->slots[c].tick; });
    auto pos_of = [&](int bb) { return bb >= 0 ? P->snaps[bb].pos : -1; };
    for (size_t k = 0; k < ord.size(); k++) {
        const pool_slot& s = P->slots[ord[k]];
        int sh = 0; for (int pg : s.blocks) sh += P->ref[pg] > 1;
        snprintf(b, sizeof b, "%s{\"id\": %d, \"positions\": %zu, \"blocks\": %zu, \"shared_blocks\": %d, \"prompt_end\": %d, \"idle_plans\": %llu, \"active\": %s, \"busy\": %s, \"states\": [%d, %d, %d, %d], \"points\": [",
                 k ? ", " : "", s.id, s.seq.size(), s.blocks.size(), sh, s.prompt_end, (unsigned long long)(P->clock - s.tick), P->live_slot == s.id ? "true" : "false",
                 s.busy ? "true" : "false", s.sh.empty() ? -1 : pos_of(s.sh[0]), pos_of(s.own[PT_PROMPT]), pos_of(s.own[PT_TAIL]), pos_of(s.own[PT_START]));
        o += b;
        // the points by position: [position, role, buffer] (the live tail has buffer -1; a point not written yet is left out)
        std::vector<std::pair<int, int>> pts;      // (position, role)
        std::vector<int> bufs;
        for (int r = 0; r < PT_NOWN; r++) if (s.own[r] >= 0 && P->snaps[s.own[r]].saved) { pts.push_back({pos_of(s.own[r]), r}); bufs.push_back(s.own[r]); }
        for (int bb : s.sh) if (P->snaps[bb].saved) { pts.push_back({pos_of(bb), 5}); bufs.push_back(bb); }
        if (P->live_slot == s.id) { pts.push_back({P->live_pos, PT_TAIL}); bufs.push_back(-1); }
        std::vector<int> pi(pts.size()); for (size_t i = 0; i < pi.size(); i++) pi[i] = (int)i;
        std::sort(pi.begin(), pi.end(), [&](int a, int c) { return pts[a].first < pts[c].first || (pts[a].first == pts[c].first && pts[a].second < pts[c].second); });
        for (size_t i = 0; i < pi.size(); i++) {
            snprintf(b, sizeof b, "%s[%d, \"%s\", %d]", i ? ", " : "", pts[pi[i]].first, role_name(pts[pi[i]].second), bufs[pi[i]]);
            o += b;
        }
        o += "]}";
    }
    // the shared points: position, buffer, written, the slots that reference them
    o += "], \"shared_points\": [";
    bool first = true;
    for (int bb = 0; bb < P->nsnap; bb++) {
        if (P->snaps[bb].refs <= 0 || (int)P->snaps[bb].toks.size() != P->snaps[bb].pos || P->snaps[bb].toks.empty()) continue;
        snprintf(b, sizeof b, "%s{\"buf\": %d, \"pos\": %d, \"saved\": %d, \"convs\": [", first ? "" : ", ", bb, P->snaps[bb].pos, P->snaps[bb].saved);
        o += b; first = false;
        bool f2 = true;
        for (const pool_slot& s : P->slots) if (sh_has(s, bb)) { snprintf(b, sizeof b, "%s%d", f2 ? "" : ", ", s.id); o += b; f2 = false; }
        o += "]}";
    }
    o += "], \"log\": [";
    static const char* kn[] = {"new", "continue", "shallow", "deep"};
    for (size_t i = 0; i < P->log.size(); i++) {
        const pool_logent& e = P->log[i];
        snprintf(b, sizeof b, "%s{\"plan\": %ld, \"conv\": %d, \"src\": %d, \"kind\": \"%s\", \"from\": \"%s\", \"prompt\": %d, \"start\": %d, \"match\": %d, \"tail\": %d, \"miss\": %d}",
                 i ? ", " : "", e.seq, e.slot, e.src, kn[e.kind & 3], role_name(e.role), e.prompt, e.start, e.match, e.tail, e.miss);
        o += b;
    }
    const pool_stats& t = P->st;
    snprintf(b, sizeof b, "], \"plans\": %ld, \"continued\": %ld, \"shared\": %ld, \"new\": %ld, \"cold\": %ld, \"evicted_slots\": %ld, \"evicted_blocks\": %ld, \"reused_tokens\": %ld, \"prompt_tokens\": %ld, ",
             t.plans, t.continued, t.shared, t.created, t.cold, t.evicted_slots, t.evicted_blocks, t.reused_tokens, t.prompt_tokens);
    o += b;
    snprintf(b, sizeof b, "\"miss_shallow\": %ld, \"miss_deep\": %ld, \"miss_tokens\": %ld, \"branches\": %ld, \"evicted_points\": %ld, \"park_fails\": %ld}",
             t.miss_shallow, t.miss_deep, t.miss_tokens, t.branches, t.evicted_points, t.park_fails);
    o += b;
    return o;
}

int pool_check(const k31_pool* P, std::string* why) {
    std::vector<int> r((size_t)P->np, 0);
    char b[256];
    for (const pool_slot& s : P->slots) {
        std::vector<int> seen;
        for (int pg : s.blocks) {
            if (pg < 0 || pg >= P->np) { snprintf(b, sizeof b, "slot %d: page %d out of range", s.id, pg); *why = b; return -1; }
            if (std::find(seen.begin(), seen.end(), pg) != seen.end()) { snprintf(b, sizeof b, "slot %d: page %d twice", s.id, pg); *why = b; return -1; }
            seen.push_back(pg); r[pg]++;
        }
        if ((int)s.seq.size() > (int)s.blocks.size() * P->bp) { snprintf(b, sizeof b, "slot %d: %zu rows in %zu blocks", s.id, s.seq.size(), s.blocks.size()); *why = b; return -1; }
        for (int k = 0; k < PT_NOWN; k++) {
            const int x = s.own[k];
            if (x < 0) continue;
            if (P->snaps[x].refs <= 0) { snprintf(b, sizeof b, "slot %d: point %d in a free buffer", s.id, k); *why = b; return -1; }
            if (!s.busy && P->snaps[x].pos > (int)s.seq.size()) { snprintf(b, sizeof b, "slot %d: point %d at %d past its %zu rows", s.id, k, P->snaps[x].pos, s.seq.size()); *why = b; return -1; }
        }
        int last = -1;
        for (int x : s.sh) {
            const pool_snapbuf& sb = P->snaps[x];
            if (sb.refs <= 0) { snprintf(b, sizeof b, "slot %d: shared point %d in a free buffer", s.id, x); *why = b; return -1; }
            if ((int)sb.toks.size() != sb.pos) { snprintf(b, sizeof b, "slot %d: shared point %d: %zu tokens at %d", s.id, x, sb.toks.size(), sb.pos); *why = b; return -1; }
            if (sb.pos < last) { snprintf(b, sizeof b, "slot %d: shared points out of order", s.id); *why = b; return -1; }
            last = sb.pos;
            if (!s.busy && (sb.pos > (int)s.seq.size() || !std::equal(sb.toks.begin(), sb.toks.end(), s.seq.begin()))) {
                snprintf(b, sizeof b, "slot %d: shared point at %d not on its tokens", s.id, sb.pos); *why = b; return -1;
            }
        }
        if (std::count(s.sh.begin(), s.sh.end(), -1)) { snprintf(b, sizeof b, "slot %d: shared point -1", s.id); *why = b; return -1; }
    }
    for (int i = 0; i < P->np; i++) if (r[i] != P->ref[i]) { snprintf(b, sizeof b, "page %d: %d uses, ref %d", i, r[i], P->ref[i]); *why = b; return -1; }
    std::vector<int> sr((size_t)P->nsnap, 0);
    for (const pool_slot& s : P->slots) {
        for (int k = 0; k < PT_NOWN; k++) if (s.own[k] >= 0) sr[s.own[k]]++;
        for (int x : s.sh) sr[x]++;
    }
    for (int i = 0; i < P->nsnap; i++) if (sr[i] != P->snaps[i].refs - (P->snaps[i].pin ? 1 : 0)) {
        snprintf(b, sizeof b, "buffer %d: %d uses, refs %d%s", i, sr[i], P->snaps[i].refs, P->snaps[i].pin ? " (pinned)" : ""); *why = b; return -1;
    }
    return 0;
}
