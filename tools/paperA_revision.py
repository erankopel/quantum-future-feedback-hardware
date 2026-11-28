#!/usr/bin/env python3
"""
Paper A, revision 1: the analyses added in response to the referees, all
re-derived from the deposited counts. Writes paperA_revision.json.

  R1  two-sided certified bracket of the baseline run (verified
      Clopper-Pearson limits), and of the other plain 4096-shot tomographies
  R2  why no finite upper end exists at 4096 shots: an explicit pair inside
      the confidence box with a real eigenvalue above one, certified in Arb
  R3  shots needed to close the bracket at the measured operating point, with
      the index range spanned by explicit pairs of the box (what any
      propagation could at best certify from the same box)
  R4  goodness of fit and model selection for the isotropic model:
      generalised least squares on the twelve pair entries with the exact
      tomographic covariance, calibrated by simulation under the null
  R5  preparation and readout: error budget over the values on record

Labels: R1 and the Arb part of R2 are certified at confidence 1 - delta
(R2 needs no statistics at all once the box is given); everything else is
float64 (explorer). Seeds are fixed. Needs numpy, scipy, python-flint.
"""
import os, sys, json, math
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import expm, polar
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paperA_cert as C                                   # noqa: E402
from flint import arb                                     # noqa: E402

DATA = os.path.join(HERE, "..", "data")
if not os.path.isdir(DATA):
    DATA = os.path.join(HERE, "..", "repo", "data")
SEED = 20261128
OUT = {}


def load(name):
    return json.load(open(os.path.join(DATA, name)))


# ------------------------------------------------------------ linear algebra
def lin_maps():
    """dA[s], dc[s]: derivative of the pair with respect to the expectation
    value <P>_s of setting s (the tomography is linear)."""
    dA = np.zeros((C.NS, 3, 3)); dc = np.zeros((C.NS, 3))
    base = {k: 0.5 for k in C.KEYS}
    A0, c0 = C.pair_from_p0(base)
    for s, k in enumerate(C.KEYS):
        q = dict(base); q[k] = 1.0          # <P>_s goes from 0 to 1
        A1, c1 = C.pair_from_p0(q)
        dA[s] = A1 - A0; dc[s] = c1 - c0
    return dA, dc


DA, DC = lin_maps()


def pair_at(p0, e, rv):
    """Pair at the point <P>_s = 2 p_s - 1 + e_s rv_s."""
    A0, c0 = C.pair_from_p0(p0)
    return A0 + np.tensordot(e * rv, DA, 1), c0 + (e * rv) @ DC


def compose(A, c, r):
    Ac, cc = np.eye(3), np.zeros(3)
    for _ in range(r):
        Ac = A @ Ac; cc = A @ cc + c
    return Ac, cc


SIG = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
       np.diag([1, -1]).astype(complex)]


def Hmat(A, c):
    I2 = np.eye(2, dtype=complex)
    J = np.zeros((4, 4), complex)
    for i in range(2):
        for j in range(2):
            E = np.zeros((2, 2), complex); E[i, j] = 1
            t = np.trace(E) / 2
            v = np.array([np.trace(SIG[k] @ E) / 2 for k in range(3)])
            w = t * c + A @ v
            M = t * I2 + sum(w[k] * SIG[k] for k in range(3))
            J += np.kron(E, M) / 2
    return J.reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4)


# =========================================================== R1: the brackets
def r1():
    res = {}
    chans = {}
    d = load("rung2_result.json")
    chans["baseline"] = (C.parse_p0(d["p0"]), d["shots"])
    d4 = load("rung4_result.json")
    chans["idle block dt=0"] = ({eval(k): v for k, v in d4["p0"]["0"].items()}, d4["shots"])
    d5 = load("rung5_result.json")
    chans["A/B plain arm"] = ({eval(k): v for k, v in d5["p0"]["0"].items()}, d5["shots"])
    d3 = load("rung3_result.json")
    chans["decoupling repeat"] = (C.parse_p0(d3["p0"]), d3["shots"])
    for name, (p0, shots) in chans.items():
        A, c = C.pair_from_p0(p0)
        b = C.bracket(p0, shots, nmax=150, verified=True, trace=(name == "baseline"))
        res[name] = dict(shots=shots, eta=C.fit_eta(A), index_point=C.index_f64(A, c),
                         index_isotropic=C.index_f64((1 - C.fit_eta(A)) * C.A_ID,
                                                     (1 - C.fit_eta(A)) * C.C_ID),
                         certified_lower=b["lower"], certified_upper=b["upper"],
                         first_unresolved=b["lower"] + 1,
                         rounds_searched=len(b["status"]), blown_at=b["blown_at"],
                         rho_min=b["rho_min"], rho_max=b["rho_max"])
        if name == "baseline":
            res[name]["trace"] = [dict(r=x["r"], status=x["status"], lmin_mid=x["lmin_mid"],
                                       q_hi=x["q_hi"], lin_max=x["lin_max"], rem_max=x["rem_max"])
                                  for x in b["rows"][:14]]
        print("R1 %-20s shots %d  eta %.4f  point %s  certified (%s, %s]"
              % (name, shots, res[name]["eta"], res[name]["index_point"],
                 b["lower"], b["upper"]))
    OUT["R1_brackets"] = res
    return chans


# ============================== R2: a non-contractive pair inside the 4096 box
def cp_box(p0, shots, alpha):
    lo, hi = {}, {}
    for k, p in p0.items():
        cnt = round(p * shots)
        l, h = C.cp_limits_float(cnt, shots, alpha)
        lo[k], hi[k] = l, h
    return lo, hi


def r2(p0, shots):
    alpha = C.DELTA / C.NS
    lo, hi = cp_box(p0, shots, alpha)
    # corner search on the exact Clopper-Pearson box: maximise the top real
    # eigenvalue of A over the corners by sign iteration on its derivative
    mid = {k: 0.5 * (lo[k] + hi[k]) for k in C.KEYS}
    half = np.array([(hi[k] - lo[k]) * (1 - 1e-9) for k in C.KEYS])   # on <P>: 2 * half-width of p
    e = np.zeros(C.NS)
    best = None
    for it in range(60):
        A, c = pair_at(mid, e, half)
        w, VR = np.linalg.eig(A)
        j = int(np.argmax(w.real))
        wl, VL = np.linalg.eig(A.T)
        jl = int(np.argmin(abs(wl - w[j])))
        u, v = VL[:, jl], VR[:, j]
        g = np.array([np.real(u @ DA[s] @ v / (u @ v)) for s in range(C.NS)])
        e_new = np.sign(g); e_new[e_new == 0] = 1.0
        if best is not None and np.array_equal(e_new, e):
            break
        e = e_new
        best = float(w[j].real)
    A, c = pair_at(mid, e, half)
    eig = np.linalg.eigvals(A)
    rho_spec = float(max(abs(eig)))
    # the corner as click probabilities, strictly inside the CP intervals
    pc = {k: mid[k] + 0.5 * e[s] * half[s] for s, k in enumerate(C.KEYS)}
    inside = all(lo[k] < pc[k] < hi[k] for k in C.KEYS)
    # Arb certificate: |tr(A^k)| > 3 for some k implies spectral radius > 1,
    # since |tr(A^k)| <= 3 rho(A)^k. Then ||A^r||_2 >= rho(A)^r > 1 for every
    # r, while a PPT composite (a two-qubit state after partial transposition)
    # has a correlation matrix of spectral norm at most one: never PPT.
    wts = {0: arb(C.W[0]), 1: arb(C.W[1])}
    expv = {k: 2 * arb(pc[k]) - 1 for k in C.KEYS}
    r_out = {}
    for prep in C.PREPS:
        r_out[prep] = [sum((wts[f] * wts[l] * expv[(prep, ms, f, l)]
                            for f in (0, 1) for l in (0, 1)), arb(0)) for ms in C.BASES]
    Ab = [[None] * 3 for _ in range(3)]
    for jx, (pp, pm) in enumerate((("x+", "x-"), ("y+", "y-"), ("z+", "z-"))):
        for i in range(3):
            Ab[i][jx] = (r_out[pp][i] - r_out[pm][i]) / 2
    cert = C.certify_spectral_radius_above_one(Ab)
    certified = cert is not None
    idx = C.index_f64(A, c, nmax=5000)
    OUT["R2_noncontractive_corner"] = dict(
        shots=shots, corner_inside_cp_box=bool(inside),
        top_real_eigenvalue=float(max(eig.real)), spectral_radius=rho_spec,
        singular_values=sorted(np.linalg.svd(A, compute_uv=False).tolist(), reverse=True),
        eigenvalues=[[float(z.real), float(z.imag)] for z in eig],
        certified_spectral_radius_above_one=certified,
        trace_power_k=(cert[0] if cert else None), abs_trace_lower=(cert[1] if cert else None),
        index_f64_up_to_5000=idx, signs=[int(x) for x in e],
        cp_halfwidth_min=float(min((hi[k] - lo[k]) / 2 for k in C.KEYS)),
        cp_halfwidth_max=float(max((hi[k] - lo[k]) / 2 for k in C.KEYS)))
    print("R2 corner inside CP box %s: spectral radius %.4f, certificate |tr A^k| > 3 at k = %s (%s), "
          "float index up to 5000: %s" % (inside, rho_spec, cert[0] if cert else None,
                                          cert[1] if cert else None, idx))


# ===================================================== R3: shots to close
def box_range(p0, shots, rounds=(2, 4, 6, 8, 10, 11, 12, 14, 17, 20, 25, 30, 40, 60)):
    """Index range spanned by explicit pairs of the (symmetric) box: for each
    listed round the two first-order extreme corners of the Rayleigh quotient."""
    rho = C.radii(p0, shots, C.DELTA / C.NS, verified=False)
    rv = np.array([rho[k] for k in C.KEYS])
    A0, c0 = C.pair_from_p0(p0)
    idxs = []
    for r in rounds:
        Ar, cr = compose(A0, c0, r)
        H0 = Hmat(Ar, cr)
        w, V = np.linalg.eigh(H0); v = V[:, 0]
        q = np.zeros(C.NS)
        h = 1e-6
        for s in range(C.NS):
            Ar1, cr1 = compose(A0 + h * DA[s], c0 + h * DC[s], r)
            q[s] = np.real(np.vdot(v, (Hmat(Ar1, cr1) - H0) @ v)) / h
        for sgn in (+1, -1):
            e = sgn * np.sign(q)
            Ab, cb = pair_at(p0, e, rv)
            ix = C.index_f64(Ab, cb, nmax=3000)
            idxs.append(ix if ix is not None else float("inf"))
    return min(idxs), max(idxs)


def r3(p0):
    rows = []
    for N in (4096, 16384, 65536, 262144, 10**6, 4 * 10**6, 10**7, 10**8, 10**9):
        b = C.bracket(p0, N, nmax=400, verified=False)
        lo_i, hi_i = box_range(p0, N)
        rows.append(dict(shots=N, certified_lower=b["lower"], certified_upper=b["upper"],
                         box_min_index=lo_i, box_max_index=(None if hi_i == float("inf") else hi_i),
                         rho_max=b["rho_max"]))
        print("R3 N=%-10d certified (%s, %s]   explicit box pairs span index %s..%s"
              % (N, b["lower"], b["upper"], lo_i, hi_i))
    OUT["R3_shots_to_close"] = dict(note="measured baseline probabilities used as the model; "
                                         "expected counts; box_* from explicit pairs (explorer)",
                                    rows=rows)


# ============================================ R4: goodness of fit of the models
def theta_of(A, c):
    return np.concatenate([A.ravel(), c])


def cov_theta(p0, shots):
    """Exact covariance of the linear-inversion estimate of (vec A, c)."""
    var = np.array([4 * p0[k] * (1 - p0[k]) / shots for k in C.KEYS])   # Var <P>_s
    L = np.concatenate([DA.reshape(C.NS, 9), DC], axis=1).T              # 12 x 72
    return L @ np.diag(var) @ L.T


def rot(w):
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return expm(K)


AID, CID = C.A_ID, C.C_ID
MODELS = {
    "M0": (1, lambda x: ((1 - x[0]) * AID, (1 - x[0]) * CID)),
    "M1": (3, lambda x: (np.diag(x) @ AID, np.diag(x) @ CID)),
    "M1p": (3, lambda x: (AID @ np.diag(x), CID.copy())),
    "M2": (4, lambda x: (np.diag(x[:3]) @ AID, np.diag(x[:3]) @ CID + np.array([0, 0, x[3]]))),
    "M3": (4, lambda x: ((1 - x[0]) * rot(x[1:4]) @ AID, (1 - x[0]) * rot(x[1:4]) @ CID)),
    "M4": (6, lambda x: (rot(x[3:6]) @ np.diag(x[:3]) @ AID, rot(x[3:6]) @ np.diag(x[:3]) @ CID)),
    "M5": (9, lambda x: (x.reshape(3, 3) @ AID, x.reshape(3, 3) @ CID)),
}


def start(name, A, c):
    eta = C.fit_eta(A)
    N = A @ np.linalg.inv(AID)
    O, _ = polar(N)
    if np.linalg.det(O) < 0:
        O = np.eye(3)
    from scipy.linalg import logm
    K = np.real(logm(O)); w = np.array([K[2, 1], K[0, 2], K[1, 0]])
    lam = np.array([np.dot(A[i], AID[i]) / np.dot(AID[i], AID[i]) for i in range(3)])
    mu = np.array([np.dot(A[:, j], AID[:, j]) / np.dot(AID[:, j], AID[:, j]) for j in range(3)])
    return {"M0": [eta], "M1": lam, "M1p": mu, "M2": list(lam) + [0.0],
            "M3": [eta] + list(w), "M4": list(lam) + list(w), "M5": N.ravel()}[name]


def gls_fit(name, A, c, Sinv_half):
    k, f = MODELS[name]
    th = theta_of(A, c)

    def resid(x):
        Am, cm = f(np.asarray(x))
        return Sinv_half @ (th - theta_of(Am, cm))
    sol = least_squares(resid, start(name, A, c), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    Am, cm = f(sol.x)
    return float(np.sum(sol.fun ** 2)), sol.x, (Am, cm)


def ideal_conditional_expectations():
    """<sigma_m> on M for each of the 72 settings, noiseless."""
    out = {}
    kets = {"z+": np.array([1, 0], complex), "z-": np.array([0, 1], complex),
            "x+": np.array([1, 1], complex) / np.sqrt(2), "x-": np.array([1, -1], complex) / np.sqrt(2),
            "y+": np.array([1, 1j], complex) / np.sqrt(2), "y-": np.array([1, -1j], complex) / np.sqrt(2)}
    basis = {0: np.array([1, 0], complex), 1: np.array([0, 1], complex)}
    for (prep, ms, f, l) in C.KEYS:
        psi = C.U8 @ np.kron(kets[prep], np.kron(basis[f], basis[l]))
        rho = np.outer(psi, psi.conj())
        rm = np.zeros((2, 2), complex)
        for i in range(2):
            for j in range(2):
                rm[i, j] = sum(rho[i * 4 + a, j * 4 + a] for a in range(4))
        out[(prep, ms, f, l)] = float(np.real(np.trace(SIG["xyz".index(ms)] @ rm)))
    return out


def r4(chans):
    res = {}
    for name in ("baseline", "idle block dt=0", "A/B plain arm"):
        p0, shots = chans[name]
        A, c = C.pair_from_p0(p0)
        S = cov_theta(p0, shots)
        w, V = np.linalg.eigh(S)
        Sinv_half = (V / np.sqrt(w)).T
        rows = {}
        for m in MODELS:
            k = MODELS[m][0]
            x2, x, (Am, cm) = gls_fit(m, A, c, Sinv_half)
            dof = 12 - k
            rows[m] = dict(k=k, chi2=x2, dof=dof, p_value=float(chi2.sf(x2, dof)),
                           log10_p=float(chi2.logsf(x2, dof) / math.log(10)),
                           aic=x2 + 2 * k, index=C.index_f64(Am, cm),
                           resid_rel=float(np.linalg.norm(A - Am) / np.linalg.norm(AID)))
            if m == "M3":
                rows[m]["eta_prime"] = float(x[0])
                rows[m]["angle_deg"] = float(np.degrees(np.linalg.norm(x[1:4])))
            if m == "M0":
                rows[m]["eta"] = float(x[0])
        rows["saturated"] = dict(k=12, chi2=0.0, dof=0, aic=24.0, index=C.index_f64(A, c))
        best = min(v["aic"] for v in rows.values())
        for v in rows.values():
            v["delta_aic"] = v["aic"] - best
        # nested likelihood-ratio steps
        lr = {}
        for a, b_ in (("M0", "M3"), ("M3", "M5"), ("M0", "M1"), ("M1", "M4"), ("M4", "M5"), ("M0", "M5")):
            dchi = rows[a]["chi2"] - rows[b_]["chi2"]; dk = rows[b_]["k"] - rows[a]["k"]
            lr["%s->%s" % (a, b_)] = dict(delta_chi2=dchi, delta_k=dk,
                                         log10_p=float(chi2.logsf(max(dchi, 0), dk) / math.log(10)))
        res[name] = dict(models=rows, nested=lr, cond_cov=float(w[-1] / w[0]))
        print("R4 %-16s " % name + "  ".join("%s chi2 %.1f/%d idx %s" % (m, rows[m]["chi2"], rows[m]["dof"], rows[m]["index"]) for m in MODELS))
    # calibration of the M0 statistic under the null, by simulation
    E_id = ideal_conditional_expectations()
    rng = np.random.default_rng(SEED)
    eta0 = res["baseline"]["models"]["M0"]["eta"]
    pnull = {k: 0.5 * (1 + (1 - eta0) * E_id[k]) for k in C.KEYS}
    A_n, c_n = C.pair_from_p0(pnull)
    stats = []
    shots = chans["baseline"][1]
    for _ in range(2000):
        ps = {k: rng.binomial(shots, pnull[k]) / shots for k in C.KEYS}
        A, c = C.pair_from_p0(ps)
        S = cov_theta(ps, shots)
        w, V = np.linalg.eigh(S)
        x2, _, _ = gls_fit("M0", A, c, (V / np.sqrt(w)).T)
        stats.append(x2)
    stats = np.array(stats)
    res["null_calibration_M0"] = dict(
        n_sim=2000, shots=shots, eta_null=eta0,
        null_pair_is_isotropic=float(np.linalg.norm(A_n - (1 - eta0) * AID)),
        mean=float(stats.mean()), var=float(stats.var()), q95=float(np.quantile(stats, 0.95)),
        q999=float(np.quantile(stats, 0.999)), max=float(stats.max()),
        chi2_11_mean=11.0, chi2_11_q95=float(chi2.ppf(0.95, 11)), chi2_11_q999=float(chi2.ppf(0.999, 11)))
    print("R4 null calibration: mean %.2f (chi2_11: 11), q95 %.2f (%.2f), max %.1f"
          % (stats.mean(), np.quantile(stats, 0.95), chi2.ppf(0.95, 11), stats.max()))
    OUT["R4_model_selection"] = res


# ================================================= R5: preparation and readout
def spam_correct(A, c, p10, p01, bloch_len):
    s = 1 - p10 - p01
    off = p01 - p10
    A2 = A / (s * bloch_len)
    c2 = (c - off * np.ones(3)) / s
    return A2, c2


def r5(p0, shots):
    A, c = C.pair_from_p0(p0)
    sp = load("rung9_spam.json")
    ledger = load("rung8_ledger.json")
    rec = dict(
        readout_submission_snapshot=load("rung2_job.json")["calibration"]["readout_err_M"],
        readout_gst_p10=sp["p1_given0"], readout_gst_p01=sp["p0_given1"],
        readout_snapshot_24Aug_1445=0.0072021484375,
        readout_snapshot_24Aug_1445_p10=0.006103515625, readout_snapshot_24Aug_1445_p01=0.00830078125,
        readout_snapshot_25Aug_1140=ledger["epochs"][0]["cal_at_submit"]["qubits"]["21"]["readout_err"],
        prep_bloch=sp["prep_bloch"], prep_bloch_length=float(np.linalg.norm(sp["prep_bloch"])),
        prep_state_infidelity=float((1 - sp["prep_bloch"][2]) / 2),
        prep_tilt_deg=float(np.degrees(np.arctan2(np.hypot(sp["prep_bloch"][0], sp["prep_bloch"][1]),
                                                  sp["prep_bloch"][2]))),
        init_error_snapshot_24Aug_1445=0.0005036278234769393)
    L = rec["prep_bloch_length"]
    scen = {}

    def add(name, p10, p01, bl):
        A2, c2 = spam_correct(A, c, p10, p01, bl)
        scen[name] = dict(p10=p10, p01=p01, bloch_length=bl, total_scale=(1 - p10 - p01) * bl,
                          eta=C.fit_eta(A2), index=C.index_f64(A2, c2),
                          index_isotropic=C.index_f64((1 - C.fit_eta(A2)) * AID, (1 - C.fit_eta(A2)) * CID),
                          choi_min_eig=float(np.linalg.eigvalsh(Hmat_choi(A2, c2))[0]))
    r_sub = rec["readout_submission_snapshot"]
    add("none", 0.0, 0.0, 1.0)
    add("readout, snapshot at submission (symmetric)", r_sub, r_sub, 1.0)
    add("readout GST + preparation GST", sp["p1_given0"], sp["p0_given1"], L)
    add("readout GST symmetric + preparation GST (as submitted)", sp["p_ro_avg"], sp["p_ro_avg"], L)
    add("readout at submission + preparation GST", r_sub, r_sub, L)
    add("readout 25 Aug snapshot + preparation GST", rec["readout_snapshot_25Aug_1140"], rec["readout_snapshot_25Aug_1140"], L)
    add("readout 24 Aug 14:45 snapshot + preparation GST", rec["readout_snapshot_24Aug_1445_p10"], rec["readout_snapshot_24Aug_1445_p01"], L)
    add("readout 24 Aug 14:45 snapshot only", rec["readout_snapshot_24Aug_1445_p10"], rec["readout_snapshot_24Aug_1445_p01"], 1.0)
    add("readout at submission + init error only", r_sub, r_sub, 1 - 2 * rec["init_error_snapshot_24Aug_1445"])
    # index as a function of the total scale: thresholds
    grid = np.linspace(1.0, 0.965, 3501)
    idx = [C.index_f64(A / s, c / 1.0) for s in grid]
    steps = []
    for i in range(1, len(grid)):
        if idx[i] != idx[i - 1]:
            steps.append(dict(scale=float(grid[i]), eta=float(1 - (1 - C.fit_eta(A)) / grid[i]),
                              index_from=idx[i - 1], index_to=idx[i]))
    # preparation tilt: rotate the input frame by the GST tilt about every
    # axis in the equatorial and polar directions; A -> A R^T
    tilt = np.radians(rec["prep_tilt_deg"])
    rng = np.random.default_rng(SEED)
    A2, c2 = spam_correct(A, c, sp["p1_given0"], sp["p0_given1"], L)
    tilt_idx = {}
    for _ in range(400):
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        R = rot(tilt * ax)
        ix = C.index_f64(A2 @ R.T, c2)
        tilt_idx[ix] = tilt_idx.get(ix, 0) + 1
    # bootstrap of two scenarios
    boot = {}
    keys = C.KEYS
    pv = np.array([p0[k] for k in keys])
    for name in ("readout GST + preparation GST", "readout 24 Aug 14:45 snapshot + preparation GST"):
        s_ = scen[name]
        dist = {}
        etas = []
        for _ in range(2000):
            ps = dict(zip(keys, rng.binomial(shots, pv) / shots))
            Ab, cb = C.pair_from_p0(ps)
            A3, c3 = spam_correct(Ab, cb, s_["p10"], s_["p01"], s_["bloch_length"])
            ix = C.index_f64(A3, c3)
            dist[ix] = dist.get(ix, 0) + 1
            etas.append(C.fit_eta(A3))
        boot[name] = dict(index_distribution={str(k): v / 2000 for k, v in sorted(dist.items())},
                          eta_sd=float(np.std(etas)))
    OUT["R5_spam_budget"] = dict(record=rec, scenarios=scen, index_steps_vs_total_scale=steps,
                                 tilt_index_counts={str(k): v for k, v in sorted(tilt_idx.items())},
                                 bootstrap=boot)
    for k, v in scen.items():
        print("R5 %-58s scale %.4f eta %.4f index %s (iso %s)" % (k, v["total_scale"], v["eta"], v["index"], v["index_isotropic"]))
    print("R5 index steps vs total scale:", [(round(s["scale"], 4), s["index_to"]) for s in steps])
    print("R5 tilt:", tilt_idx, " boot:", boot)


def Hmat_choi(A, c):
    """Choi matrix (not partially transposed), unit trace."""
    I2 = np.eye(2, dtype=complex)
    J = np.zeros((4, 4), complex)
    for i in range(2):
        for j in range(2):
            E = np.zeros((2, 2), complex); E[i, j] = 1
            t = np.trace(E) / 2
            v = np.array([np.trace(SIG[k] @ E) / 2 for k in range(3)])
            w = t * c + A @ v
            M = t * I2 + sum(w[k] * SIG[k] for k in range(3))
            J += np.kron(E, M) / 2
    return J


# =========================================== R6: bias of the point estimate
def h_linear_maps():
    Z3, z3 = np.zeros((3, 3)), np.zeros(3)
    Hc0 = Hmat(Z3, z3)
    HA = np.zeros((3, 3, 4, 4), complex); Hc = np.zeros((3, 4, 4), complex)
    for k in range(3):
        e = np.zeros(3); e[k] = 1
        Hc[k] = Hmat(Z3, e) - Hc0
        for j in range(3):
            E = np.zeros((3, 3)); E[k, j] = 1
            HA[k, j] = Hmat(E, z3) - Hc0
    return Hc0, HA, Hc


def batch_lmin(Ab, cb, R):
    """lam[b, r-1] = lmin(H_r) for a batch of pairs."""
    Hc0, HA, Hc = h_linear_maps()
    B = Ab.shape[0]
    Ac = np.broadcast_to(np.eye(3), (B, 3, 3)).copy(); cc = np.zeros((B, 3))
    lam = np.zeros((B, R)); Hmean = np.zeros((R, 4, 4), complex)
    for r in range(R):
        Ac = np.einsum("bik,bkj->bij", Ab, Ac)
        cc = np.einsum("bik,bk->bi", Ab, cc) + cb
        H = Hc0 + np.einsum("bkj,kjpq->bpq", Ac, HA) + np.einsum("bk,kpq->bpq", cc, Hc)
        lam[:, r] = np.linalg.eigvalsh(H)[:, 0]
        Hmean[r] = H.mean(axis=0)
    return lam, Hmean


def r6(chans):
    rng = np.random.default_rng(SEED + 6)
    res = {}
    R = 40
    for name in ("baseline", "idle block dt=0"):
        p0, _ = chans[name]
        pv = np.array([p0[k] for k in C.KEYS])
        A0, c0 = C.pair_from_p0(p0)
        lam0, _ = batch_lmin(A0[None], c0[None], R)
        idx0 = int(np.argmax(lam0[0] >= 0)) + 1
        rows = []
        for N in (1024, 4096, 16384, 65536, 262144, 1048576):
            B = 20000
            E = 2 * rng.binomial(N, pv, size=(B, C.NS)) / N - 1
            Ab = np.einsum("bs,sij->bij", E, DA); cb = E @ DC
            lam, Hmean = batch_lmin(Ab, cb, R)
            ppt = lam >= 0
            idx = np.where(ppt.any(axis=1), ppt.argmax(axis=1) + 1, R + 1)
            dist = {int(k): float((idx == k).mean()) for k in np.unique(idx)}
            rr = idx0 - 1            # the round index (0-based) at which the true pair first is PPT
            lam_mean = lam[:, rr].mean(); lam_sd = lam[:, rr].std()
            lam_of_mean = float(np.linalg.eigvalsh(Hmean[rr])[0])
            rows.append(dict(shots=N, resamples=B, index_distribution=dist,
                             mean_index=float(idx.mean()), p_above=float((idx > idx0).mean()),
                             p_below=float((idx < idx0).mean()),
                             lmin_true=float(lam0[0, rr]), lmin_mean=float(lam_mean), lmin_sd=float(lam_sd),
                             bias=float(lam_mean - lam0[0, rr]),
                             bias_concavity=float(lam_mean - lam_of_mean),
                             bias_composition=float(lam_of_mean - lam0[0, rr]),
                             bias_times_shots=float((lam_mean - lam0[0, rr]) * N),
                             se_of_bias=float(lam_sd / np.sqrt(B))))
            print("R6 %-16s N=%-8d index %d: mean %.3f P(>)=%.3f P(<)=%.3f | lmin(H_%d): true %+.5f mean %+.5f sd %.5f | concavity %+.2e composition %+.2e"
                  % (name, N, idx0, idx.mean(), (idx > idx0).mean(), (idx < idx0).mean(), idx0,
                     lam0[0, rr], lam_mean, lam_sd, lam_mean - lam_of_mean, lam_of_mean - lam0[0, rr]))
        res[name] = dict(index_true=idx0, rows=rows)
    OUT["R6_bias"] = res


# ============================= R7: the in-loop correction, with certificates
def r7():
    led = load("rung8_ledger.json")
    rng = np.random.default_rng(SEED + 7)
    rows = []
    for ep in led["epochs"]:
        if ep["arm"] != "both":
            continue
        shots = ep["shots"]
        arms = {}
        for tag, key in (("plain", "0"), ("corrected", "1")):
            p0 = {eval(k): v for k, v in ep["p0"][key].items()}
            A, c = C.pair_from_p0(p0)
            b = C.bracket(p0, shots, nmax=60, verified=True)
            pv = np.array([p0[k] for k in C.KEYS])
            E = 2 * rng.binomial(shots, pv, size=(4000, C.NS)) / shots - 1
            lam, _ = batch_lmin(np.einsum("bs,sij->bij", E, DA), E @ DC, 40)
            ppt = lam >= 0
            idx = np.where(ppt.any(axis=1), ppt.argmax(axis=1) + 1, 41)
            arms[tag] = dict(eta=C.fit_eta(A), index=C.index_f64(A, c),
                             certified_lower=b["lower"], certified_upper=b["upper"],
                             boot_index_q025=float(np.quantile(idx, 0.025)),
                             boot_index_q975=float(np.quantile(idx, 0.975)),
                             boot_index_mean=float(idx.mean()), _idx=idx)
        p_gain = float((arms["corrected"]["_idx"] > arms["plain"]["_idx"]).mean())
        d = (arms["corrected"]["_idx"] - arms["plain"]["_idx"])
        for t in arms:
            del arms[t]["_idx"]
        rows.append(dict(epoch=ep["epoch"], shots=shots, plain=arms["plain"], corrected=arms["corrected"],
                         boot_p_corrected_above_plain=p_gain, boot_gain_mean=float(d.mean()),
                         boot_gain_q025=float(np.quantile(d, 0.025)), boot_gain_q975=float(np.quantile(d, 0.975)),
                         recorded=(ep["index_measured"], ep["corrected"]["index_measured"])))
        print("R7 epoch %d: plain idx %d cert>%d [%g,%g] | corrected idx %d cert>%d [%g,%g] | P(gain>0)=%.4f gain 95%% [%g,%g]"
              % (ep["epoch"], arms["plain"]["index"], arms["plain"]["certified_lower"],
                 arms["plain"]["boot_index_q025"], arms["plain"]["boot_index_q975"],
                 arms["corrected"]["index"], arms["corrected"]["certified_lower"],
                 arms["corrected"]["boot_index_q025"], arms["corrected"]["boot_index_q975"], p_gain,
                 np.quantile(d, 0.025), np.quantile(d, 0.975)))
    OUT["R7_inloop_correction"] = rows


if __name__ == "__main__":
    chans = r1()
    p0, shots = chans["baseline"]
    r2(p0, shots)
    r3(p0)
    r4(chans)
    r5(p0, shots)
    r6(chans)
    r7()
    json.dump(OUT, open(os.path.join(DATA, "paperA_revision.json"), "w"), indent=1)
    print("wrote paperA_revision.json")
