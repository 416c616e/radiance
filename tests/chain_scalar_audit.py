#!/usr/bin/env python3
"""chain_scalar_audit.py BUILD_DIR OUT_DIR [--check] [--target gfx1201|gfx1030] [--all] [--files F...]

A chained wait ends with an acquire: the agent-scope fence for the vector caches and, unless the kernel's wait is the
variant that leaves it out, `s_dcache_inv` for the scalar data cache (libr4d/r4d_chain.h, libgfx1030/r2d_chain.h).
A kernel may use that variant only when nothing it reads behind the wait goes through a scalar load. This audit
compiles every HIP unit that holds a chained kernel to target assembly with the build's own flags
(compile_commands.json) and checks each chained (`r4dchain`) kernel: one that has no `s_dcache_inv` must have no
scalar load, from a base other than the kernel argument segment (parsed from `.amdhsa_kernel`: s[0:1] on gfx1201,
s[4:5] on gfx1030), behind its in-kernel acquire (`global_inv` at device/system scope or `buffer_gl0_inv`/
`buffer_gl1_inv` on gfx1030).

--target gfx1201|gfx1030 picks the backend and offload arch (default: auto-detect from compile_commands.json).
--all audits every unit containing `r4dchain` (default on gfx1030 is units containing `r2d_chain_wait_vec`).
--files ... restricts auditing to units matching the given relative paths or basenames.
--list also lists the kernels that keep it, with their scalar-load counts.
--check exits 1 when a kernel breaks that rule. Without it the kernels that skip the instruction are listed.
A unit's assembly is kept in OUT_DIR and compiled again only when the build's own object for that unit is newer
(the build rebuilds the object whenever the source, a header or the command changes), or when AUDIT_FLAGS is set.
--reuse keeps any assembly already there; --fresh compiles every unit."""
import json, sys, os, re, shlex, subprocess, multiprocessing, concurrent.futures as cf


def parse_args(argv):
    pos = []
    target = None
    files = []
    all_units = False
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--target" and i + 1 < len(argv):
            target = argv[i + 1]
            i += 2
            continue
        if a == "--files":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                files.append(argv[i])
                i += 1
            continue
        if a == "--all":
            all_units = True
            i += 1
            continue
        if a.startswith("--"):
            i += 1
            continue
        pos.append(a)
        i += 1
    return pos, target, all_units, files


args, target, all_units, file_filter = parse_args(sys.argv)
bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
check = "--check" in sys.argv
os.makedirs(out, exist_ok=True)
# Compile and walk J units at a time: the cores this process may use, at most 24 (CMake passes the
# same figure as J and as the test's PROCESSORS). Each compile is a whole backend unit, minutes for
# the largest, so a fixed 24 would overload a smaller machine.
J = int(os.environ.get("J") or min(24, len(os.sched_getaffinity(0))))
cc = json.load(open(bd + "/compile_commands.json"))
if target is None:
    has_r4d = any(e["file"].endswith(".hip") and "/libr4d/" in e["file"] for e in cc)
    has_r2d = any(e["file"].endswith(".hip") and "/libgfx1030/" in e["file"] for e in cc)
    target = "gfx1030" if (not has_r4d and has_r2d) else "gfx1201"
if target not in ("gfx1201", "gfx1030"):
    sys.exit(f"chain_scalar_audit: unsupported --target {target}")


def file_has_token(path, token):
    try:
        with open(path, "r", errors="replace") as f:
            return token in f.read()
    except OSError:
        return False


def match_filter(path):
    if not file_filter:
        return True
    norm = path.replace("\\", "/")
    base = os.path.basename(norm)
    return any(norm.endswith(ff.replace("\\", "/")) or base == ff for ff in file_filter)


if target == "gfx1030":
    tok = "r4dchain" if all_units else "r2d_chain_wait_vec"
    units = [e for e in cc if e["file"].endswith(".hip") and "/libgfx1030/" in e["file"]
             and match_filter(e["file"]) and file_has_token(e["file"], tok)]
else:
    units = [e for e in cc if e["file"].endswith(".hip") and match_filter(e["file"]) and
             ("/libr4d/" in e["file"] or "/core/device/" in e["file"] or "/core/sched/" in e["file"])]


def sregs(t):
    """The scalar registers an operand names, [] for anything else (v, exec, vcc, an immediate)."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", t)
    return [int(m.group(1))] if m else []


def fresh(e, s):
    """The assembly at `s` is newer than the build's object for unit `e`: nothing it depends on has changed since."""
    obj = e.get("output")
    if not obj:
        return False
    obj = os.path.join(e["directory"], obj)
    try:
        return os.path.getmtime(s) > os.path.getmtime(obj)
    except OSError:
        return False


def run(e):
    a = shlex.split(e["command"])
    o = []
    i = 0
    while i < len(a):
        if a[i] == "-o":
            i += 2; continue
        if a[i] == "-c":
            i += 1; continue
        if a[i].startswith("--offload-arch=") and a[i] != f"--offload-arch={target}":
            i += 1; continue
        if a[i] == "--no-offload-compress":
            i += 1; continue
        o.append(a[i]); i += 1
    s = out + "/" + os.path.basename(e["file"]) + ".s"
    o += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
    if "--reuse" in sys.argv and os.path.exists(s):
        return s
    if "--fresh" not in sys.argv and not os.environ.get("AUDIT_FLAGS") and fresh(e, s):
        return s
    o = [x for x in o if x != e["file"]] + ["--offload-device-only", "-S", "-o", s, e["file"]]
    r = subprocess.run(o, cwd=e["directory"], capture_output=True, text=True)
    if r.returncode:
        print("FAIL", e["file"], r.stderr[-400:])
        return None
    return s


with cf.ThreadPoolExecutor(J) as ex:
    sfs = [s for s in ex.map(run, units) if s]
LABEL = re.compile(r"^(\.LBB\w+):")
FALL = re.compile(r"^; %bb\.\d+:")
BRANCH = re.compile(r"^s_(c?branch)\w*\s+(\.LBB\w+)")


def vregs(t):
    """The vector registers an operand names, [] for anything else."""
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"v(\d+)", t)
    return [int(m.group(1))] if m else []


def imm(t):
    return re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)", t) is not None


def blocks(lines):
    """Splits a kernel's instructions into basic blocks: (label or None, [instruction], [successor label or
    index of the next block]). s_trap does not end one: after a divergent trap the other lanes run on."""
    out = [[None, [], []]]
    for s in lines:
        m = LABEL.match(s)
        if m or FALL.match(s):
            if out[-1][1] or out[-1][0]:
                out.append([m.group(1) if m else None, [], []])
            elif m:
                out[-1][0] = m.group(1)
            continue
        if not s or s.startswith((".", ";")):
            continue
        out[-1][1].append(s)
        op = s.split()[0]
        b = BRANCH.match(s)
        if b or op in ("s_endpgm", "s_setpc_b64"):
            out.append([None, [], []])
    out = [b for b in out if b[1] or b[0]]
    for i, b in enumerate(out):
        last = b[1][-1] if b[1] else ""
        op = last.split()[0] if last else ""
        m = BRANCH.match(last)
        if m:
            b[2].append(m.group(2))
            if m.group(1) == "cbranch":
                b[2].append(i + 1)
        elif op not in ("s_endpgm", "s_setpc_b64"):
            b[2].append(i + 1)
    return out


def step(st, s, row):
    """One instruction's effect on (known scalar registers, known spill lanes, acquired): known means holding the
    kernel argument segment pointer, an address derived from it, a value read back from it in the registers or a
    spill lane, or a literal. A scalar load behind the acquire whose base is not known counts against `row`."""
    k, lanes, acq = st
    op = s.split()[0]
    ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
    if op in ("buffer_gl0_inv", "buffer_gl1_inv") or (
            op.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s)):
        return k, lanes, True
    if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
        base = None if op.startswith("s_buffer") else sregs(ops[1])
        if acq and not (base and all(r in k for r in base)) and row is not None:
            row["after"] += 1
            if len(row["ex"]) < 2:
                row["ex"].append(s)
        return k - set(sregs(ops[0])), lanes, acq
    if op == "v_writelane_b32" and len(ops) >= 3 and vregs(ops[0]) and ops[2].isdigit():
        key = (vregs(ops[0])[0], int(ops[2]))
        src = sregs(ops[1])
        ok = (src and all(r in k for r in src)) or imm(ops[1])
        return k, (lanes | {key}) if ok else (lanes - {key}), acq
    if op == "v_readlane_b32" and len(ops) >= 3 and sregs(ops[0]) and vregs(ops[1]) and ops[2].isdigit():
        d = set(sregs(ops[0]))
        ok = (vregs(ops[1])[0], int(ops[2])) in lanes
        return (k | d) if ok else (k - d), lanes, acq
    if ops and vregs(ops[0]) and op.startswith("v_"):
        dv = set(vregs(ops[0]))
        # A carry-out (v_add_co_u32 v13, s2, ...) also writes its scalar destination.
        ds = set(sregs(ops[1])) if "_co_" in op and len(ops) > 1 else set()
        return k - ds, {x for x in lanes if x[0] not in dv}, acq
    if ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
        d = set(sregs(ops[0]))
        srcs = ops[1:]

        def kn(t):
            r = sregs(t)
            return (r and all(x in k for x in r)) or imm(t)
        derived = False
        if op in ("s_mov_b64", "s_mov_b32") and srcs:
            derived = kn(srcs[0])
        elif op in ("s_add_nc_u64", "s_add_u32", "s_add_co_u32", "s_add_nc_u32", "s_add_co_ci_u32",
                    "s_addc_u32") and srcs:
            derived = sregs(srcs[0]) != [] and kn(srcs[0])
        elif op in ("s_cselect_b32", "s_cselect_b64") and len(srcs) >= 2:
            derived = kn(srcs[0]) and kn(srcs[1])
        return (k | d) if derived else (k - d), lanes, acq
    return k, lanes, acq


def _zero_step(zeros, s):
    """Track scalar registers definitely known to hold 0 and detect dead fallthrough after
    `s_and_saveexec_b32 _, sR; s_cbranch_execz ...` when sR is known 0."""
    op = s.split()[0]
    ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
    if op == "s_and_saveexec_b32" and len(ops) >= 2:
        src = sregs(ops[1])
        exec_zero = bool(src) and all(r in zeros for r in src)
        return (zeros - set(sregs(ops[0]))), exec_zero
    if op == "s_mov_b32" and len(ops) >= 2:
        d = set(sregs(ops[0]))
        if ops[1] == "0":
            return zeros | d, False
        return zeros - d, False
    if op == "s_mov_b64" and len(ops) >= 2:
        d = set(sregs(ops[0]))
        if ops[1] == "0":
            return zeros | d, False
        return zeros - d, False
    if op == "s_and_b32" and len(ops) >= 3:
        d = set(sregs(ops[0]))
        r1, r2 = sregs(ops[1]), sregs(ops[2])
        if (ops[1] == "0" or (r1 and all(r in zeros for r in r1)) or
                ops[2] == "0" or (r2 and all(r in zeros for r in r2))):
            return zeros | d, False
        return zeros - d, False
    if ops and vregs(ops[0]) and op.startswith("v_") and len(ops) > 1:
        if "_co_" in op or "_u64_" in op or "_i64_" in op or "_div_scale_" in op:
            return zeros - set(sregs(ops[1])), False
    if ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
        return zeros - set(sregs(ops[0])), False
    return zeros, False


def _confirm_path_sensitive(bs, at, init_k, bad_sites, unreachable_bad):
    """When meet-over-all-paths flags a post-acquire s_load whose base is not proven kernarg,
    re-check reachability distinguishing zero-predicate guard registers (`s_mov 0` +
    `s_and_saveexec_b32 _, sR; s_cbranch_execz`) so LLVM split-tail paths like r2d_chain_done()
    do not produce false positives. Strictly sound: unknown edges are always followed."""
    # Collect candidate guard regs read by `s_and_saveexec_b32 _, sR` in any block.
    guard_regs = set()
    for b in bs:
        for s in b[1]:
            if s.startswith("s_and_saveexec_b32 "):
                ops = [o.strip() for o in s.split(None, 1)[1].split(",")]
                if len(ops) >= 2:
                    guard_regs.update(sregs(ops[1]))
    if not guard_regs:
        return bad_sites

    # Bounded state search: track (bb_idx, bad_known_flag_per_base?) -> keep exact (k, acq, gzero).
    # Only remember zeros for guard_regs to keep state space tiny.
    start_state = (0, init_k, frozenset(), False, frozenset())
    seen = {start_state}
    work = [start_state]
    # Preserve findings in blocks with no modeled CFG edge (e.g. jump-table targets behind
    # s_setpc_b64): path-sensitive reachability may only refine reachable blocks.
    real_bad = dict(unreachable_bad)
    cap = 50000
    while work and len(seen) < cap:
        i, k_f, lanes_f, acq, gzero = work.pop()
        st = (set(k_f), set(lanes_f), acq)
        zeros = set(gzero)
        exec_zero = False
        b = bs[i]
        for insn_i, s in enumerate(b[1]):
            tmp_row = {"after": 0, "ex": []}
            st = step(st, s, tmp_row if (i, insn_i) in bad_sites else None)
            if tmp_row["after"]:
                real_bad[(i, insn_i)] = s
            op_s = s.split()[0]
            zeros, ez = _zero_step(zeros, s)
            if ez:
                exec_zero = True
            elif not op_s.startswith("s_cbranch_exec") and (
                    "exec" in s or op_s.startswith(("v_cmpx", "s_call", "s_swappc")) or
                    "_saveexec_" in op_s):
                exec_zero = False
        nz = frozenset(zeros & guard_regs)
        nk = frozenset(st[0])
        nl = frozenset(st[1])
        na = st[2]
        last = b[1][-1] if b[1] else ""
        is_execz_branch = exec_zero and last.startswith("s_cbranch_execz ")
        succs = [b[2][0]] if (is_execz_branch and b[2]) else b[2]
        for t in succs:
            j = at.get(t) if isinstance(t, str) else t
            if j is None or j >= len(bs):
                continue
            ns = (j, nk, nl, na, nz)
            if ns not in seen:
                seen.add(ns)
                work.append(ns)
    if len(seen) >= cap:
        # Conservative fallback: never suppress if search hit cap.
        return bad_sites
    return real_bad


def audit(row, lines, init_k=frozenset({0, 1})):
    """Forward dataflow over the kernel's blocks: a register is known at a block's entry only when it is known on
    every path into it, and the block is behind the acquire when any path into it is."""
    bs = blocks(lines)
    at = {b[0]: i for i, b in enumerate(bs) if b[0]}
    entry = [None] * len(bs)
    entry[0] = (init_k, frozenset(), False)
    work = [0]
    while work:
        i = work.pop()
        st = (set(entry[i][0]), set(entry[i][1]), entry[i][2])
        for s in bs[i][1]:
            st = step(st, s, None)
        for t in bs[i][2]:
            j = at.get(t) if isinstance(t, str) else t
            if j is None or j >= len(bs):
                continue
            new = (frozenset(st[0]), frozenset(st[1]), st[2])
            old = entry[j]
            if old is not None:
                new = (old[0] & new[0], old[1] & new[1], old[2] or new[2])
            if new != old:
                entry[j] = new
                work.append(j)
    bad_sites = {}
    for i, b in enumerate(bs):
        # A block no edge reaches is checked as if behind the acquire with nothing known: the
        # audit may only miss a load by proving it safe.
        st = (set(entry[i][0]), set(entry[i][1]), entry[i][2]) if entry[i] is not None else (set(), set(), True)
        for insn_i, s in enumerate(b[1]):
            tmp_row = {"after": 0, "ex": []}
            st = step(st, s, tmp_row)
            if tmp_row["after"]:
                bad_sites[(i, insn_i)] = s
    if bad_sites and not row["dc"]:
        unreachable_bad = {site: msg for site, msg in bad_sites.items() if entry[site[0]] is None}
        bad_sites = _confirm_path_sensitive(bs, at, init_k, bad_sites, unreachable_bad)
    row["after"] = len(bad_sites)
    row["ex"] = list(bad_sites.values())[:2]


def parse_kernarg_sgprs(lines):
    """Return {kernel_name: frozenset({lo, hi})} for each .amdhsa_kernel block."""
    karg = {}
    i = 0
    while i < len(lines):
        m = re.match(r"^\s*\.amdhsa_kernel\s+(\S+)", lines[i])
        if m:
            nm = m.group(1)
            priv = disp = qptr = 0
            i += 1
            while i < len(lines) and ".end_amdhsa_kernel" not in lines[i]:
                s = lines[i].strip()
                if s.startswith(".amdhsa_user_sgpr_private_segment_buffer"):
                    priv = int(s.split()[1])
                elif s.startswith(".amdhsa_user_sgpr_dispatch_ptr"):
                    disp = int(s.split()[1])
                elif s.startswith(".amdhsa_user_sgpr_queue_ptr"):
                    qptr = int(s.split()[1])
                i += 1
            off = priv * 4 + disp * 2 + qptr * 2
            karg[nm] = frozenset({off, off + 1})
        i += 1
    return karg


def audit_file(fn):
    """Every chained kernel of one unit's assembly, audited: a row per kernel."""
    default_k = frozenset({4, 5}) if target == "gfx1030" else frozenset({0, 1})
    all_lines = open(fn, errors="replace").read().splitlines()
    karg = parse_kernarg_sgprs(all_lines)
    cur = None
    rows = []
    body = []
    for line in all_lines:
        m = re.match(r"^(_Z\S+):\s*; @", line)
        if m:
            if cur is not None:
                audit(cur, body, karg.get(cur["name"], default_k))
            cur = None
            body = []
            # Only chained kernels are reported, so only their bodies are walked: the others are most
            # of every unit, and walking them took minutes.
            if "r4dchain" in m.group(1):
                cur = {"name": m.group(1), "dc": 0, "after": 0, "ex": []}
                rows.append(cur)
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith(".Lfunc_end"):
            audit(cur, body, karg.get(cur["name"], default_k))
            cur = None
            continue
        if s.startswith("s_dcache_inv"):
            cur["dc"] += 1
        body.append(s)
    if cur is not None:
        audit(cur, body, karg.get(cur["name"], default_k))
    return rows


bad = nk = skip = keep = 0
# One process a unit: the walk is pure Python, and the units are independent. Forked, not the
# default forkserver (Python 3.14): this script is top-level code that a fresh interpreter would rerun.
with cf.ProcessPoolExecutor(J, mp_context=multiprocessing.get_context("fork")) as ex:
    per_file = list(ex.map(audit_file, sorted(sfs)))
for rows in per_file:
    for r in rows:
        if "r4dchain" not in r["name"]:
            continue
        nk += 1
        if r["dc"]:
            keep += 1
            if "--list" in sys.argv:
                print("keeps s_dcache_inv: %-90s scalar loads behind the acquire: %d" % (r["name"][:90], r["after"]))
            continue
        skip += 1
        if r["after"]:
            bad += 1
        print("%s skips s_dcache_inv: %-90s scalar loads behind the acquire: %d %s" %
              ("BAD" if r["after"] else "ok ", r["name"][:90], r["after"], r["ex"]))
print("chained kernels %d: keep s_dcache_inv %d, skip it %d, of those with a scalar load behind the acquire %d" %
      (nk, keep, skip, bad))
sys.exit(1 if (check and bad) else 0)
