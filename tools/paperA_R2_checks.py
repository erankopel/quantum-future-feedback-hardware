#!/usr/bin/env python3
"""Paper A, second revision (PHYSSCR-157679.R2): the checks added in response to
the referees, in one script. Writes data/paperA_R2_checks.json and exits
non-zero if any published number fails to reproduce.

  1. Tables 2, 4 and 5 and Figure 2(a) recomputed with whole-number counts,
     round(N p_s), and verified exact Clopper-Pearson limits for them; every
     entry must equal the deposited one (which used beta quantiles at the
     non-integer expected counts).
  2. A rigorous uniform upper end over the confidence box (Appendix B):
     s = ||A_0||_2 + d >= sup ||A(e)||_2, gamma >= sup |c(e)|,
     kappa = gamma / (1 - s); every pair is PPT at the first r with
     (1 - kappa)/4 > (1/2) s^r sqrt(3 + kappa^2).
  3. Wall-clock timings of the certification on representative cases.
  4. Assumption (S) on the per-shot record of the 4096-shot hardware run:
     four-block homogeneity, lag-one autocorrelation and runs tests.
  5. Noiseless simulation of the executed circuits of the first in-loop job
     with an injected local Z phase on qubit 21 or 36, or a conditional ZZ
     phase, after each CZ of the link (21,36); the phase is fitted to the mean
     plain-arm angle of Table 9 and the corrected arm is then predicted.
  6. Stability of the eight-resample gate-set bootstrap standard deviation.

Inputs: data/*.json of this deposit, and two provider files in data/raw/
(the result of job da5vbee1vhnc73fmj5i0, with per-shot outcomes, and the
submission record of job da6oc9bsq5js73bj0c2g, with the executed circuits in
QPY). Steps 1 to 3 need python-flint; step 5 needs qiskit (QPY loader only).
"""
import os, sys, io, json, math, time, base64, zlib, platform
import numpy as np
from scipy import stats
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RAW = os.path.join(DATA, "raw")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import paperA_cert as C
import paperA_revision as R
from flint import arb

ALPHA = C.DELTA / C.NS
OUT = dict(note="whole-number counts round(N p) and verified exact Clopper-Pearson limits")
FAIL = []


def jload(name):
    return json.load(open(os.path.join(DATA, name)))


def as_counts(p0, N):
    """Point estimates of a run returning, in every setting, the whole-number count nearest N p."""
    return {k: round(p * N) / N for k, p in p0.items()}


def pair_and_radii_v(p0, shots):
    """As C.pair_and_radii, with verified exact Clopper-Pearson limits for integer counts."""
    rho = C.radii(p0, shots, ALPHA, verified=True)
    A, c = C.pair_from_p0(p0)
    r_rad = {prep: np.array([sum(C.W[f] * C.W[l] * rho[(prep, ms, f, l)] for f in (0, 1) for l in (0, 1))
                             for ms in C.BASES]) for prep in C.PREPS}
    c_rad = (r_rad["z+"] + r_rad["z-"]) / 2
    A_rad = np.zeros((3, 3))
    for j, (pp, pm) in enumerate((("x+", "x-"), ("y+", "y-"), ("z+", "z-"))):
        A_rad[:, j] = (r_rad[pp] + r_rad[pm]) / 2
    return A, c, A_rad, c_rad


def check(label, new, old):
    if tuple(new) != tuple(old):
        FAIL.append("%s: %s, deposited %s" % (label, new, old))


# ------------------------------------------------------------------ 1. tables
sim = jload("sim_probabilities.json")
P = lambda eps: C.parse_p0(sim["levels"]["%g" % eps]["p0"])
old_t, old_r = jload("paperA_tables.json"), jload("paperA_revision.json")

t2, old2 = [], {(r["eps"], r["shots"]): r for r in old_t["table_estimator"]}
for eps, shots_list in ((3e-3, (10**6, 10**8)), (1e-3, (10**6, 10**7, 10**8)), (1e-4, (10**7, 10**8))):
    for N in shots_list:
        A, c, A_rad, c_rad = pair_and_radii_v(as_counts(P(eps), N), N)
        cp = C.bracket_balls(A, c, A_rad, c_rad, two_sided=False)
        rh = C.hoeffding_radius(N)
        hf = C.bracket_balls(A, c, np.full((3, 3), rh), np.full(3, rh), two_sided=False)
        o = old2[(eps, N)]
        t2.append(dict(eps=eps, shots=N, hoeffding_lower=hf["lower"], cp_lower=cp["lower"]))
        check("T2 %g %g" % (eps, N), (hf["lower"], cp["lower"]), (o["hoeffding_lower"], o["cp_lower"]))
OUT["table2"] = t2

t4, old4 = [], {(r["eps"], r["shots"]): r for r in old_t["table_affine"]}
for eps in (3e-3, 1e-3, 1e-4):
    for N in (10**5, 10**6, 10**7, 10**8, 10**9):
        p0 = as_counts(P(eps), N)
        A, c, A_rad, c_rad = pair_and_radii_v(p0, N)
        bb = C.bracket_balls(A, c, A_rad, c_rad, two_sided=True, nmax=300)
        af = C.bracket(p0, N, nmax=300, verified=True, norm_rem=True)
        o = old4[(eps, N)]
        t4.append(dict(eps=eps, shots=N, balls=(bb["lower"], bb["upper"]), affine=(af["lower"], af["upper"])))
        check("T4 %g %g balls" % (eps, N), (bb["lower"], bb["upper"]), tuple(o["balls"]))
        check("T4 %g %g affine" % (eps, N), (af["lower"], af["upper"]), tuple(o["affine"]))
OUT["table4"] = t4
print("tables 2 and 4 done", flush=True)


# ------------------------------------------------------------------ 2. Table 5 and the uniform upper end
def uniform_upper(p0, N):
    rho = C.radii(p0, N, ALPHA, verified=True)
    A, c = C.affine_pair(p0, rho)
    d, s = C.box_norms(A)
    cmax = arb(0)
    for i in range(3):
        cmax += (abs(c[i].mid) + c[i].lin()) ** 2
    cmax = arb(cmax.upper()).sqrt()
    out = dict(s=float(s.upper()), c_sup=float(cmax.upper()), kappa=None, upper=None)
    if not (s.upper() < 1):
        return out
    kappa = arb((cmax / (1 - s)).upper())
    out["kappa"] = float(kappa.upper())
    if not (kappa.upper() < 1):
        return out
    gap, k = (1 - kappa) / 4, arb((3 + kappa ** 2).sqrt() / 2)
    r, sr = 1, arb(s)
    while not ((gap - sr * k).lower() > 0):
        r += 1
        sr = arb((sr * s).upper())
    out["upper"] = r
    return out


base = jload("rung2_result.json")
p_hw, N_hw = C.parse_p0(base["p0"]), base["shots"]
old5 = {r["shots"]: r for r in old_r["R3_shots_to_close"]["rows"]}
t5 = []
for N in (16384, 65536, 262144, 10**6, 4 * 10**6, 10**7, 10**8, 10**9):
    p0 = as_counts(p_hw, N)
    b = C.bracket(p0, N, nmax=400, verified=True)
    o = old5[N]
    row = dict(shots=N, certified=(b["lower"], b["upper"]))
    check("T5 %d" % N, row["certified"], (o["certified_lower"], o["certified_upper"]))
    if N <= 10**7:
        lo_i, hi_i = R.box_range(p0, N)
        row["box_pairs"] = (lo_i, None if hi_i == float("inf") else hi_i)
        check("T5 %d pairs" % N, row["box_pairs"], (o["box_min_index"], o["box_max_index"]))
        row["uniform"] = uniform_upper(p0, N)
    t5.append(row)
    print("T5", row, flush=True)
OUT["table5"] = t5
for N, want in ((65536, None), (262144, None), (10**6, 73), (4 * 10**6, 51), (10**7, 46)):
    got = [r for r in t5 if r["shots"] == N][0]["uniform"]["upper"]
    check("uniform upper %d" % N, (got,), (want,))

# ------------------------------------------------------------------ 3. timings
timing = []
t = time.perf_counter(); C.radii(p_hw, N_hw, ALPHA, verified=True)
timing.append(dict(case="verified CP limits, 72 settings, 4096 shots", seconds=time.perf_counter() - t))
for label, p0, N, nmax in (("hardware run, 4096 shots", p_hw, N_hw, 150),
                           ("eps=1e-3, 1e7 shots", as_counts(P(1e-3), 10**7), 10**7, 300),
                           ("eps=1e-4, 1e9 shots", as_counts(P(1e-4), 10**9), 10**9, 300),
                           ("eps=1e-4, 1e6 shots", as_counts(P(1e-4), 10**6), 10**6, 300)):
    t = time.perf_counter(); b = C.bracket(p0, N, nmax=nmax, verified=True); dt = time.perf_counter() - t
    timing.append(dict(case=label, seconds=dt, rounds=len(b["status"]), bracket=(b["lower"], b["upper"]),
                       blown_at=b["blown_at"]))
A, c, A_rad, c_rad = pair_and_radii_v(as_counts(P(1e-3), 10**7), 10**7)
t = time.perf_counter(); C.bracket_balls(A, c, A_rad, c_rad, two_sided=True, nmax=300)
timing.append(dict(case="independent intervals, eps=1e-3, 1e7 shots, 300 rounds", seconds=time.perf_counter() - t))
timing.append(dict(machine=platform.machine(), cpus=os.cpu_count(), python=platform.python_version()))
OUT["timing"] = timing
print("timings", [round(x.get("seconds", 0), 2) for x in timing], flush=True)


# ------------------------------------------------------------------ 4. per-shot tests
def nd(v):
    return np.load(io.BytesIO(zlib.decompress(base64.b64decode(v))), allow_pickle=False)


raw = json.load(open(os.path.join(RAW, "job-da5vbee1vhnc73fmj5i0-result.json")))
keys = [tuple(k) for k in jload("rung2_job.json")["keys"]]
bits = np.array([(nd(pr["__value__"]["data"]["__value__"]["fields"]["c"]["__value__"]["array"]["__value__"])[:, 0] & 1)
                 .astype(np.int8) for pr in raw["__value__"]["pub_results"]])
dev = max(abs(float((bits[i] == 0).mean()) - p_hw[keys[i]]) for i in range(len(keys)))
if dev > 1e-12:
    FAIL.append("per-shot record does not reproduce p0 (%.2e)" % dev)
n = bits.shape[1]
chi_b, zl, zr, num, den = [], [], [], 0.0, 0.0
for i in range(len(keys)):
    x = (bits[i] == 0).astype(float)
    blocks = x.reshape(4, -1); succ = blocks.sum(1); tot = np.full(4, blocks.shape[1]); pb = succ.sum() / tot.sum()
    chi_b.append(float(np.sum((succ - tot * pb) ** 2 / (tot * pb * (1 - pb)))) if 0 < pb < 1 else 0.0)
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if 0 < x.mean() < 1 else 0.0
    zl.append(r1 * np.sqrt(n))
    n1 = x.sum(); n0 = n - n1; runs = 1 + int(np.sum(x[1:] != x[:-1]))
    mu = 2 * n1 * n0 / n + 1; var = 2 * n1 * n0 * (2 * n1 * n0 - n) / (n ** 2 * (n - 1))
    zr.append((runs - mu) / np.sqrt(var) if var > 0 else 0.0)
    v = x - x.mean(); num += float(np.dot(v[:-1], v[1:])); den += float(np.dot(v, v))
zl, zr = np.array(zl), np.array(zr)
OUT["shot_order_tests"] = dict(
    shots=n, settings=len(keys),
    blocks=dict(chi2=sum(chi_b), dof=3 * len(keys), p=float(stats.chi2.sf(sum(chi_b), 3 * len(keys))),
                worst_setting_p_bonferroni=float(min(1, len(keys) * min(stats.chi2.sf(x, 3) for x in chi_b)))),
    lag1=dict(chi2=float(np.sum(zl ** 2)), dof=len(keys), p=float(stats.chi2.sf(np.sum(zl ** 2), len(keys))),
              pooled_r=num / den, pooled_se=1 / np.sqrt(len(keys) * (n - 1))),
    runs=dict(chi2=float(np.sum(zr ** 2)), dof=len(keys), p=float(stats.chi2.sf(np.sum(zr ** 2), len(keys)))))
print("per-shot tests", json.dumps(OUT["shot_order_tests"]), flush=True)

# ------------------------------------------------------------------ 5. injected-phase simulation
from qiskit import qpy
import paper7_core as P7

info = json.load(open(os.path.join(RAW, "job-da6oc9bsq5js73bj0c2g-info.json")))
circs = [qpy.load(io.BytesIO(zlib.decompress(base64.b64decode(
    (p[0] if isinstance(p, list) else p)["__value__"]))))[0] for p in info["params"]["pubs"]]
ep = [e for e in jload("rung8_ledger.json")["epochs"] if e.get("job_id") == "da6oc9bsq5js73bj0c2g"][0]
ekeys = [tuple(k) for k in ep["keys"]]
plain_idx = [i for i, k in enumerate(ekeys) if k[0] == 0]
corr_idx = [i for i, k in enumerate(ekeys) if k[0] == 1]
QMAP = {21: 0, 22: 1, 36: 2}
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]); X = np.array([[0, 1], [1, 0]], complex)
CZd = np.array([[1, 1], [1, -1]], complex)


def rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


def apply1(psi, U, q):
    psi = psi.reshape(2, 2, 2)
    return np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q).reshape(8)


def apply_diag2(psi, d, q1, q2):
    psi = psi.reshape(2, 2, 2).copy()
    for b1 in (0, 1):
        for b2 in (0, 1):
            idx = [slice(None)] * 3; idx[q1] = b1; idx[q2] = b2
            psi[tuple(idx)] *= d[b1, b2]
    return psi.reshape(8)


def p0_of(circ, inject=None, phi=0.0):
    psi = np.zeros(8, complex); psi[0] = 1; mloc = None
    for inst in circ.data:
        name = inst.operation.name
        qs = [QMAP[circ.find_bit(q).index] for q in inst.qubits]
        if name == "rz":
            psi = apply1(psi, rz(float(inst.operation.params[0])), qs[0])
        elif name == "sx":
            psi = apply1(psi, SX, qs[0])
        elif name == "x":
            psi = apply1(psi, X, qs[0])
        elif name == "cz":
            psi = apply_diag2(psi, CZd, qs[0], qs[1])
            if inject and sorted(qs) == [0, 2]:                       # link (21,36)
                if inject == "Z_21":
                    psi = apply1(psi, rz(phi), 0)
                elif inject == "Z_36":
                    psi = apply1(psi, rz(phi), 2)
                elif inject == "ZZ":
                    e = np.exp(1j * phi / 2)
                    psi = apply_diag2(psi, np.array([[1 / e, e], [e, 1 / e]]), 0, 2)
        elif name == "measure":
            mloc = qs[0]
        elif name in ("barrier", "delay"):
            pass
        else:
            raise ValueError(name)
    pr = np.abs(psi.reshape(2, 2, 2)) ** 2
    return float(pr.sum(axis=tuple(a for a in range(3) if a != mloc))[0])


def pair_for(idxs, inject=None, phi=0.0):
    return C.pair_from_p0({tuple(ekeys[i][1:]): p0_of(circs[i], inject, phi) for i in idxs})


def summarize(A, c):
    return dict(angle=P7.polar_angle_deg(A), eta=C.fit_eta(A), eta_rot=P7.eta_after_rotation(A),
                index=C.index_f64(A, c))


A0, c0 = pair_for(plain_idx)
g0 = float(np.max(np.abs(A0 - C.A_ID)))
if g0 > 1e-12:
    FAIL.append("noiseless simulation does not return the ideal pair (%.2e)" % g0)
hw = dict(plain_angle=np.mean([20.7, 20.5, 19.3, 21.1]), corr_angle=np.mean([10.0, 8.9, 9.4, 11.8]),
          d_eta=np.mean([0.193 - 0.111, 0.201 - 0.102, 0.184 - 0.108, 0.206 - 0.112]),
          d_eta_rot=np.mean([0.157 - 0.103, 0.167 - 0.094, 0.153 - 0.100, 0.170 - 0.100]))
fits = {}
for inj in ("Z_21", "Z_36", "ZZ"):
    grid = np.linspace(-40, 40, 161)
    ang = []
    for g in grid:
        a = P7.polar_angle_deg(pair_for(plain_idx, inj, math.radians(g))[0])
        ang.append(np.nan if a is None else a)
    ang = np.array(ang); res = []
    for i in range(len(grid) - 1):
        if np.isfinite(ang[i]) and np.isfinite(ang[i + 1]) and \
                (ang[i] - hw["plain_angle"]) * (ang[i + 1] - hw["plain_angle"]) < 0:
            g = brentq(lambda x: P7.polar_angle_deg(pair_for(plain_idx, inj, math.radians(x))[0]) - hw["plain_angle"],
                       grid[i], grid[i + 1], xtol=1e-6)
            sp = summarize(*pair_for(plain_idx, inj, math.radians(g)))
            sq = summarize(*pair_for(corr_idx, inj, math.radians(g)))
            res.append(dict(phi_deg=g, plain=sp, corrected=sq, d_eta=sp["eta"] - sq["eta"],
                            d_eta_rot=sp["eta_rot"] - sq["eta_rot"]))
            print("%-4s phi %+7.2f: corrected angle %.2f (hw %.1f), d eta %.3f (hw %.3f), d eta' %.3f (hw %.3f)"
                  % (inj, g, sq["angle"], hw["corr_angle"], res[-1]["d_eta"], hw["d_eta"], res[-1]["d_eta_rot"],
                     hw["d_eta_rot"]), flush=True)
    fits[inj] = res
OUT["injected_phase_sim"] = dict(job=ep["job_id"], theta_deg=ep["theta_deg"], noiseless_max_dev=g0,
                                 correction_alone=summarize(*pair_for(corr_idx)), hardware=hw, fits=fits)
best = [f for f in fits["Z_21"] if f["phi_deg"] < 0][0]
for lab, got, want in (("phi", best["phi_deg"], -15.74), ("corrected angle", best["corrected"]["angle"], 9.02),
                       ("d eta", best["d_eta"], 0.110), ("d eta'", best["d_eta_rot"], 0.081)):
    if abs(got - want) > 0.01 * max(1, abs(want)):
        FAIL.append("injected phase %s: %.3f, text %.3f" % (lab, got, want))

# ------------------------------------------------------------------ 6. gate-set bootstrap stability
gst = {}
for tag in ("2136", "2122"):
    d = jload("gst_bootgi_%s.json" % tag)
    e = np.array([b["eigphase"] for b in d["boots"]]); n_ = len(e); s = e.std(ddof=1)
    gst[tag] = dict(n=n_, point=d["point_eigphase"], bias=float(e.mean() - d["point_eigphase"]), sd=float(s),
                    sd_ci95=(float(s * np.sqrt((n_ - 1) / stats.chi2.ppf(0.975, n_ - 1))),
                             float(s * np.sqrt((n_ - 1) / stats.chi2.ppf(0.025, n_ - 1)))),
                    loo_sd_range=(float(min(np.delete(e, i).std(ddof=1) for i in range(n_))),
                                  float(max(np.delete(e, i).std(ddof=1) for i in range(n_)))))
OUT["gst_bootstrap"] = gst

json.dump(OUT, open(os.path.join(DATA, "paperA_R2_checks.json"), "w"), indent=1, default=float)
if FAIL:
    print("FAILED:\n  " + "\n  ".join(FAIL))
    sys.exit(1)
print("all revision-2 checks reproduce the published numbers")
