#!/usr/bin/env python3
"""
Paper A, revision: self-contained certified bracket on the index of the
population linear-inversion pair, from the 72 stored click probabilities.

No qiskit and no pulse_engine are needed. The affine-arithmetic core is the
one of hardware/register4_affine.py (same class, same remainder rule, same
Choi construction); what is new in this file is

  * verified Clopper-Pearson limits: the floating-point limits are moved
    outward and the binomial tail at the moved limit is checked in Arb, so
    the interval that enters the arithmetic is proved to contain the exact
    Clopper-Pearson interval;
  * a two-sided search: the loop does not stop at the first unresolved
    round, it records the status of every round up to nmax, so that the
    first round certified PPT (the upper end of the bracket) is found when
    it exists and its absence is reported when it does not;
  * diagnostics of the enclosure (first-order span and remainder per round).

Labels: everything returned by bracket() is "certified at confidence
1 - delta" (formerly certified-given-shots): interval arithmetic on verified
binomial confidence limits, Bonferroni over the 72 settings.
"""
import os, sys, math
import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "repo", "src"),
             HERE):
    if os.path.isfile(os.path.join(cand, "velocity_probe.py")):
        sys.path.insert(0, cand)
        break

from flint import arb, acb, ctx                                   # noqa: E402
ctx.prec = 256
from velocity_probe import U, QR1, HOLD, tau, bloch_pair, choi_pt_lmin  # noqa: E402

DELTA = 1e-3
NS = 72
P_HOLD = float(HOLD)
U8 = U(QR1["theta"], QR1["phi"], QR1["kappa"], QR1["beta"])
A_ID, C_ID = bloch_pair(U8, tau(P_HOLD))

PREPS = ("z+", "z-", "x+", "x-", "y+", "y-")
BASES = ("x", "y", "z")
KEYS = [(p, m, f, l) for p in PREPS for m in BASES for f in (0, 1) for l in (0, 1)]
W = {0: (1 + P_HOLD) / 2, 1: (1 - P_HOLD) / 2}


# ------------------------------------------------------------ float pipeline
def parse_p0(d):
    """rung*_result.json stores keys as str(tuple); return {(prep,meas,f,l): p}."""
    out = {}
    for k, v in d.items():
        out[eval(k) if isinstance(k, str) else tuple(k)] = float(v)
    return out


def pair_from_p0(p0):
    exp = {k: 2 * v - 1 for k, v in p0.items()}
    r_out = {}
    for prep in PREPS:
        r_out[prep] = np.array([sum(W[f] * W[l] * exp[(prep, ms, f, l)]
                                    for f in (0, 1) for l in (0, 1))
                                for ms in BASES])
    c = (r_out["z+"] + r_out["z-"]) / 2
    A = np.zeros((3, 3))
    for j, (pp, pm) in enumerate((("x+", "x-"), ("y+", "y-"), ("z+", "z-"))):
        A[:, j] = (r_out[pp] - r_out[pm]) / 2
    return A, c


def fit_eta(A, Aid=A_ID):
    return 1.0 - float(np.sum(A * Aid) / np.sum(Aid * Aid))


def anisotropy(A, Aid=A_ID):
    s = 1.0 - fit_eta(A, Aid)
    return float(np.linalg.norm(A - s * Aid) / np.linalg.norm(Aid))


def index_f64(A, c, nmax=2000):
    """First r with lmin(H_r) >= 0 (float64, explorer). None if not reached."""
    Ac, cc = np.eye(3), np.zeros(3)
    for r in range(1, nmax + 1):
        Ac = A @ Ac
        cc = A @ cc + c
        if choi_pt_lmin(Ac, cc) >= 0:
            return r
    return None


def lmin_trajectory(A, c, nmax):
    Ac, cc = np.eye(3), np.zeros(3)
    out = []
    for r in range(1, nmax + 1):
        Ac = A @ Ac
        cc = A @ cc + c
        out.append(choi_pt_lmin(Ac, cc))
    return out


# ------------------------------------------------- Clopper-Pearson, verified
def cp_limits_float(k, n, alpha):
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def cp_limits_verified(k, n, alpha, widen=1e-9):
    """Limits (lo, hi) with lo <= L_CP and hi >= U_CP, proved in Arb.

    L_CP solves P(X >= k | p) = alpha/2, i.e. I_p(k, n-k+1) = alpha/2, and the
    tail is increasing in p, so I_lo(k, n-k+1) <= alpha/2 proves lo <= L_CP.
    U_CP solves P(X <= k | p) = alpha/2, i.e. 1 - I_p(k+1, n-k) = alpha/2, and
    that tail is decreasing in p, so 1 - I_hi(k+1, n-k) <= alpha/2 proves
    hi >= U_CP. k must be an integer count.
    """
    assert float(k).is_integer(), "verified limits need an integer count"
    k = int(k)
    lo, hi = cp_limits_float(k, n, alpha)
    half = arb(alpha) / 2
    if k > 0:
        ok = False
        for w in (widen, 1e-7, 1e-5, 1e-3):
            cand = lo * (1 - w)
            tail = arb(cand).beta_lower(arb(k), arb(n - k + 1), regularized=True)
            if (half - tail).lower() > 0:
                lo, ok = cand, True
                break
        assert ok, "could not verify the lower Clopper-Pearson limit"
    if k < n:
        ok = False
        for w in (widen, 1e-7, 1e-5, 1e-3):
            cand = hi + (1 - hi) * w
            tail = 1 - arb(cand).beta_lower(arb(k + 1), arb(n - k), regularized=True)
            if (half - tail).lower() > 0:
                hi, ok = cand, True
                break
        assert ok, "could not verify the upper Clopper-Pearson limit"
    return lo, hi


def radii(p0, shots, alpha, verified=True):
    """Per-setting radius rho_s on the expectation value <P> = 2 p - 1, for the
    box symmetric about the point estimate: rho_s = 2 max(p - lo, hi - p).
    The symmetric box contains the Clopper-Pearson interval."""
    out = {}
    for k_, p in p0.items():
        cnt = p * shots
        if verified and abs(cnt - round(cnt)) < 1e-6:
            lo, hi = cp_limits_verified(round(cnt), shots, alpha)
        else:
            # modelled (non-integer expected) counts: floating-point limits
            lo = 0.0 if cnt <= 0 else float(beta_dist.ppf(alpha / 2, cnt, shots - cnt + 1))
            hi = 1.0 if cnt >= shots else float(beta_dist.ppf(1 - alpha / 2, cnt + 1, shots - cnt))
        out[k_] = 2 * max(p - lo, hi - p) * (1 + 1e-12)
    return out


# ---------------------------------------------------------------- affine core
class Aff:
    """x = mid + sum_s coef[s] e_s (+/- rem), e_s in [-1, 1]; arb throughout."""
    __slots__ = ("mid", "coef", "rem", "_span")

    def __init__(self, mid, coef=None, rem=None):
        self.mid = mid if isinstance(mid, arb) else arb(mid)
        self.coef = coef if coef is not None else [arb(0)] * NS
        self.rem = rem if rem is not None else arb(0)
        self._span = None

    def lin(self):
        s = arb(0)
        for c in self.coef:
            s += abs(c)
        return arb(s.upper())

    def span(self):
        if self._span is None:
            self._span = arb((self.lin() + self.rem).upper())
        return self._span

    def __add__(self, o):
        if isinstance(o, Aff):
            return Aff(self.mid + o.mid,
                       [a + b for a, b in zip(self.coef, o.coef)],
                       self.rem + o.rem)
        return Aff(self.mid + o, self.coef[:], self.rem)

    __radd__ = __add__

    def __neg__(self):
        return Aff(-self.mid, [-c for c in self.coef], self.rem)

    def __sub__(self, o):
        return self + (-o)

    def scale(self, s):
        s = s if isinstance(s, arb) else arb(s)
        return Aff(self.mid * s, [c * s for c in self.coef],
                   arb((self.rem * abs(s)).upper()))

    def __mul__(self, o):
        if not isinstance(o, Aff):
            return self.scale(o)
        a0, b0 = self.mid, o.mid
        coef = [a0 * bc + b0 * ac for ac, bc in zip(self.coef, o.coef)]
        rem = abs(a0) * o.rem + abs(b0) * self.rem + self.span() * o.span()
        return Aff(a0 * b0, coef, arb(rem.upper()))

    def bounds(self):
        lo = self.mid - self.span()
        hi = self.mid + self.span()
        return arb(lo.lower()), arb(hi.upper())


def mat_vec(M, v):
    return [sum((M[i][k] * v[k] for k in range(3)), Aff(0)) for i in range(3)]


def mat_mat(M, N):
    return [[sum((M[i][k] * N[k][j] for k in range(3)), Aff(0))
             for j in range(3)] for i in range(3)]


def affine_pair(p0, rho):
    """(A, c) as affine forms over the 72 setting symbols, exact combos."""
    sym = {k: i for i, k in enumerate(KEYS)}
    exp = {}
    for k in KEYS:
        coef = [arb(0)] * NS
        coef[sym[k]] = arb(rho[k])
        exp[k] = Aff(arb(2 * p0[k] - 1), coef, arb(0))
    r_out = {}
    for prep in PREPS:
        r_out[prep] = [sum((exp[(prep, ms, f, l)].scale(W[f] * W[l])
                            for f in (0, 1) for l in (0, 1)), Aff(0))
                       for ms in BASES]
    c = [(r_out["z+"][i] + r_out["z-"][i]).scale(0.5) for i in range(3)]
    A = [[None] * 3 for _ in range(3)]
    for j, (pp, pm) in enumerate((("x+", "x-"), ("y+", "y-"), ("z+", "z-"))):
        for i in range(3):
            A[i][j] = (r_out[pp][i] - r_out[pm][i]).scale(0.5)
    return A, c


def choi_pt_affine(A, c):
    """H as a 4x4 of (re: Aff, im: Aff), mirroring velocity_probe.choi_pt_lmin."""
    Z = Aff(0)
    J = [[(Z, Z) for _ in range(4)] for _ in range(4)]
    for i in range(2):
        for j in range(2):
            t = 0.5 if i == j else 0.0
            vx = 0.5 * ((1 if (i == 1 and j == 0) else 0) +
                        (1 if (i == 0 and j == 1) else 0))
            vy_im = 0.5 * ((1 if (i == 0 and j == 1) else 0) -
                           (1 if (i == 1 and j == 0) else 0))
            vz = 0.5 * ((1 if (i == 0 and j == 0) else 0) -
                        (1 if (i == 1 and j == 1) else 0))
            w_re, w_im = [], []
            for k in range(3):
                re = c[k].scale(t) + A[k][0].scale(vx) + A[k][2].scale(vz)
                im = A[k][1].scale(vy_im)
                w_re.append(re); w_im.append(im)
            M = [[(Z, Z), (Z, Z)], [(Z, Z), (Z, Z)]]
            M[0][0] = (w_re[2] + t, w_im[2])
            M[1][1] = (Aff(t) - w_re[2], -w_im[2])
            M[0][1] = (w_re[0] + w_im[1], w_im[0] - w_re[1])
            M[1][0] = (w_re[0] - w_im[1], w_im[0] + w_re[1])
            for a in range(2):
                for b in range(2):
                    re, im = J[2 * i + a][2 * j + b]
                    J[2 * i + a][2 * j + b] = (re + M[a][b][0].scale(0.5),
                                               im + M[a][b][1].scale(0.5))
    H = [[None] * 4 for _ in range(4)]
    for i in range(2):
        for a in range(2):
            for j in range(2):
                for b in range(2):
                    H[2 * j + a][2 * i + b] = J[2 * i + a][2 * j + b]
    return H


def certify_round(H, eta_H=None):
    """(npt, ppt, lmin_mid, q_hi, lmin_lo, dmax, ...) over the whole symbol box.

    eta_H, when given, is a rigorous bound on the spectral norm of the part of
    H(e) beyond first order (the norm form of the remainder). The certificate
    then uses, for each of the two tests, the smaller of the entrywise and the
    norm bound; both are valid, so the minimum is valid."""
    H0 = np.array([[complex(float(H[p][q][0].mid.mid()),
                            float(H[p][q][1].mid.mid()))
                    for q in range(4)] for p in range(4)])
    wv, V = np.linalg.eigh(H0)
    v = V[:, 0]

    # Rayleigh numerator v+ H(e) v as an affine form. The weights conj(v_p) v_q
    # are formed in Arb from the float64 components of v, so the form is the
    # exact quadratic form of that vector (up to enclosed rounding).
    va = [acb(float(v[p].real), float(v[p].imag)) for p in range(4)]
    dd = acb(0)
    for p in range(4):
        dd += va[p] * va[p].conjugate()
    num = Aff(0)
    for p in range(4):
        for q in range(4):
            sw = va[p].conjugate() * va[q]
            num = num + H[p][q][0].scale(sw.real) - H[p][q][1].scale(sw.imag)
    q_lo, q_hi = num.bounds()
    if eta_H is not None:
        # v+ H(e) v <= v+ H0 v + sum_s |v+ H_s v| + eta_H |v|^2
        alt = num.mid + num.lin() + arb(eta_H) * arb(dd.real.upper())
        if alt.upper() < q_hi.upper():
            q_hi = arb(alt.upper())
    # sign of the Rayleigh quotient equals the sign of the numerator
    npt = q_hi.upper() < 0

    fro2 = arb(0)
    for p in range(4):
        for q in range(4):
            fro2 += H[p][q][0].span() ** 2 + H[p][q][1].span() ** 2
    dmax = arb(fro2.upper()).sqrt()
    if eta_H is not None:
        lin2 = arb(0)
        for p in range(4):
            for q in range(4):
                lin2 += H[p][q][0].lin() ** 2 + H[p][q][1].lin() ** 2
        alt = arb(lin2.upper()).sqrt() + arb(eta_H)
        if alt.upper() < dmax.upper():
            dmax = arb(alt.upper())

    # PPT over the box: lmin(H(e)) >= lmin(H0) - ||H(e) - H0||_2 (Weyl) and
    # ||H(e) - H0||_2 <= dmax. lmin(H0) > dmax is certified by Sylvester's
    # criterion applied to the Hermitian matrix H0 - dmax I: all four leading
    # principal minors positive. No eigenvector and no gap assumption enter.
    Hm = [[acb(H[p][q][0].mid, H[p][q][1].mid) for q in range(4)]
          for p in range(4)]
    ppt = sylvester_pd(Hm, arb(dmax.upper()))
    return npt, ppt, float(wv[0]), float(q_hi.upper()), float(wv[0]) - float(dmax.upper()), \
        float(dmax.upper()), float(wv[1] - wv[0]), 0.0


def _det(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    tot = acb(0)
    for j in range(n):
        minor = [[M[i][k] for k in range(n) if k != j] for i in range(1, n)]
        tot += (-1) ** j * M[0][j] * _det(minor)
    return tot


def sylvester_pd(Hm, shift):
    """True iff every leading principal minor of (Hm - shift I) is certified
    positive. Hm is Hermitian mathematically, so the minors are real; the real
    part of each acb determinant encloses the true value."""
    n = len(Hm)
    G = [[Hm[p][q] - (acb(shift) if p == q else acb(0)) for q in range(n)] for p in range(n)]
    for k in range(1, n + 1):
        dk = _det([row[:k] for row in G[:k]])
        if not (dk.real.lower() > 0):
            return False
    return True


def box_norms(A):
    """Rigorous (d, s): d >= sup_e ||A(e) - A0||_2 and s >= sup_e ||A(e)||_2
    over the symbol box, from the first-order spans of the input pair (the
    input pair is exactly affine, it has no remainder)."""
    S = [[A[i][j].lin() for j in range(3)] for i in range(3)]
    fro = arb(0)
    for i in range(3):
        for j in range(3):
            fro += S[i][j] ** 2
    fro = arb(fro.upper()).sqrt()
    n1 = max((float((S[0][j] + S[1][j] + S[2][j]).upper()) for j in range(3)))
    ninf = max((float((S[i][0] + S[i][1] + S[i][2]).upper()) for i in range(3)))
    d = min(float(fro.upper()), math.sqrt(n1 * ninf) * (1 + 1e-12))
    # ||A0||_2 <= t  iff  t^2 I - A0^T A0 is positive semidefinite; certify a
    # float candidate t by Sylvester's criterion in Arb.
    A0f = np.array([[float(A[i][j].mid.mid()) for j in range(3)] for i in range(3)])
    t = float(np.linalg.norm(A0f, 2)) * (1 + 1e-9) + 1e-12
    M0 = [[A[i][j].mid for j in range(3)] for i in range(3)]
    G = [[arb(t) ** 2 * (1 if i == j else 0) - sum((M0[k][i] * M0[k][j] for k in range(3)), arb(0))
          for j in range(3)] for i in range(3)]
    m1 = G[0][0]
    m2 = G[0][0] * G[1][1] - G[0][1] * G[1][0]
    m3 = (G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1])
          - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
          + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]))
    assert m1.lower() > 0 and m2.lower() > 0 and m3.lower() > 0, "norm bound not certified"
    return arb(d), arb(t + d)


def bracket(p0, shots, delta=DELTA, nmax=300, rho=None, verified=True,
            trace=False, norm_rem=True):
    """Two-sided certified bracket on the index of every pair in the box.

    Returns dict(lower, upper, status[r], ...): lower < n_idx <= upper for
    every pair in the box; upper is None when no round up to nmax is certified
    PPT. The lower bound uses rounds 1..lower all certified NPT; the upper
    bound uses one round certified PPT (Definition of the index as a minimum,
    no monotonicity assumed)."""
    alpha = delta / NS
    if rho is None:
        rho = radii(p0, shots, alpha, verified=verified)
    A, c = affine_pair(p0, rho)
    Acc = [[Aff(1) if i == j else Aff(0) for j in range(3)] for i in range(3)]
    ccc = [Aff(0)] * 3
    status, rows = [], []
    lower, upper = None, None
    blown = None
    # norm form of the remainder (Theorem, part on the remainder):
    #   eps_{r+1} <= s eps_r + d ell_r,   phi_{r+1} <= s phi_r + d lam_r,
    # d >= sup ||A(e) - A0||_2, s >= sup ||A(e)||_2, ell_r (lam_r) >= sup of the
    # Frobenius (Euclidean) norm of the first-order part of A^(r) (c^(r)).
    d_bound, s_bound = box_norms(A)
    eps_A, eps_c = arb(0), arb(0)
    for r in range(1, nmax + 1):
        if norm_rem and r > 1:
            ell = arb(0); lam = arb(0)
            for i in range(3):
                lam += ccc[i].lin() ** 2
                for j in range(3):
                    ell += Acc[i][j].lin() ** 2
            eps_A = arb((s_bound * eps_A + d_bound * arb(ell.upper()).sqrt()).upper())
            eps_c = arb((s_bound * eps_c + d_bound * arb(lam.upper()).sqrt()).upper())
        Acc = mat_mat(A, Acc)
        ccc = [x + y for x, y in zip(mat_vec(A, ccc), c)]
        H = choi_pt_affine(Acc, ccc)
        eta_H = None
        if norm_rem:
            # ||H(A, c) - H(A', c')||_F = (1/2) sqrt(||A - A'||_F^2 + ||c - c'||^2)
            eta_H = arb(((eps_A ** 2 + eps_c ** 2).sqrt() / 2).upper())
        npt, ppt, lm, qhi, lmlo, dmax, gap, res = certify_round(H, eta_H)
        st = "NPT" if npt else ("PPT" if ppt else "?")
        status.append(st)
        if trace:
            lin = max(float(Acc[i][j].lin().upper()) for i in range(3) for j in range(3))
            rem = max(float(Acc[i][j].rem.upper()) for i in range(3) for j in range(3))
            rows.append(dict(r=r, status=st, lmin_mid=lm, q_hi=qhi, lmin_lo=lmlo,
                             dmax=dmax, lin_max=lin, rem_max=rem,
                             eps_A=float(eps_A.upper()), eps_c=float(eps_c.upper())))
        if lower is None and not npt:
            lower = r - 1
        if ppt and upper is None:
            upper = r
            break
        if dmax > 1e6:
            blown = r
            break
    if lower is None:
        lower = nmax
    return dict(lower=lower, upper=upper, status=status, rows=rows,
                blown_at=blown, shots=shots, delta=delta,
                d_bound=float(d_bound.upper()), s_bound=float(s_bound.upper()),
                rho_max=max(rho.values()), rho_min=min(rho.values()))


def box_spectral_bound(p0, rho):
    """Rigorous-in-exact-arithmetic (float64 here, explorer) upper bound on
    the spectral norm of A(e) over the box: ||A0||_2 + sum_s rho_s ||A_s||_2,
    and the sharper ||A0||_2 + || |dA| ||_2 with |dA| the entrywise span."""
    A0, _ = pair_from_p0(p0)
    span = np.zeros((3, 3))
    for j, (pp, pm) in enumerate((("x+", "x-"), ("y+", "y-"), ("z+", "z-"))):
        for i, ms in enumerate(BASES):
            span[i, j] = 0.5 * sum(W[f] * W[l] * (rho[(pp, ms, f, l)] + rho[(pm, ms, f, l)])
                                   for f in (0, 1) for l in (0, 1))
    return float(np.linalg.norm(A0, 2)), float(np.linalg.norm(span, 2)), span


# ------------------------------------------------ independent per-entry balls
def choi_pt_balls(A, c):
    """PT-Choi matrix with arb-ball entries (same construction as above)."""
    out = [[None] * 4 for _ in range(4)]
    Aa = [[Aff(A[i][j]) for j in range(3)] for i in range(3)]
    ca = [Aff(c[i]) for i in range(3)]
    H = choi_pt_affine(Aa, ca)
    for p in range(4):
        for q in range(4):
            out[p][q] = acb(H[p][q][0].mid, H[p][q][1].mid)
    return out


def bracket_balls(A, c, A_rad, c_rad, nmax=300, two_sided=True):
    """Independent-ball propagation (Section on the estimator): every entry of
    the pair is an Arb ball, composed over r rounds in ball arithmetic.
    NPT test as in the deposited register 3: an eigenvalue of every matrix in
    the ball lies within the residual of the midpoint Rayleigh quotient, so
    lmin <= q_mid + residual. PPT test: Sylvester on the ball matrix."""
    Ab = [[arb(float(A[i][j]), float(A_rad[i][j])) for j in range(3)] for i in range(3)]
    cb = [arb(float(c[i]), float(c_rad[i])) for i in range(3)]
    Ac = [[arb(1) if i == j else arb(0) for j in range(3)] for i in range(3)]
    cc = [arb(0)] * 3
    lower, upper, status = None, None, []
    for r in range(1, nmax + 1):
        Ac = [[sum((Ab[i][k] * Ac[k][j] for k in range(3)), arb(0)) for j in range(3)]
              for i in range(3)]
        cc = [sum((Ab[i][k] * cc[k] for k in range(3)), arb(0)) + cb[i] for i in range(3)]
        if any(not math.isfinite(float(Ac[i][j].rad())) or float(Ac[i][j].rad()) > 1e6
               for i in range(3) for j in range(3)):
            break
        H = choi_pt_balls(Ac, cc)
        Hf = np.array([[complex(float(H[i][j].real.mid()), float(H[i][j].imag.mid()))
                        for j in range(4)] for i in range(4)])
        _, V = np.linalg.eigh(Hf)
        v = [acb(float(V[i, 0].real), float(V[i, 0].imag)) for i in range(4)]
        num, den = acb(0), acb(0)
        for i in range(4):
            for j in range(4):
                num += v[i].conjugate() * H[i][j] * v[j]
            den += v[i].conjugate() * v[i]
        qm = (num / den).real.mid()
        res2 = acb(0)
        for i in range(4):
            sacc = acb(0)
            for j in range(4):
                sacc += H[i][j] * v[j]
            dvec = sacc - acb(qm) * v[i]
            res2 += dvec * dvec.conjugate()
        rho = (res2.sqrt() / den.sqrt()).real
        npt = (arb(qm) + rho.upper()).upper() < 0
        ppt = (not npt) and sylvester_pd(H, arb(0))
        status.append("NPT" if npt else ("PPT" if ppt else "?"))
        if lower is None and not npt:
            lower = r - 1
            if not two_sided and not ppt:
                break
        if ppt:
            upper = r
            break
    if lower is None:
        lower = len(status)
    return dict(lower=lower, upper=upper, status=status)


def pair_and_radii(p0, shots, alpha):
    """Pair and the per-entry radii of the propagated Clopper-Pearson intervals
    (register 3): each entry carries the weighted combination of the radii of
    the settings it is built from."""
    rho = radii(p0, shots, alpha, verified=False)
    A, c = pair_from_p0(p0)
    r_rad = {}
    for prep in PREPS:
        r_rad[prep] = np.array([sum(W[f] * W[l] * rho[(prep, ms, f, l)]
                                    for f in (0, 1) for l in (0, 1)) for ms in BASES])
    c_rad = (r_rad["z+"] + r_rad["z-"]) / 2
    A_rad = np.zeros((3, 3))
    for j, (pp, pm) in enumerate((("x+", "x-"), ("y+", "y-"), ("z+", "z-"))):
        A_rad[:, j] = (r_rad[pp] + r_rad[pm]) / 2
    return A, c, A_rad, c_rad


def hoeffding_radius(shots, delta=DELTA):
    """Radius on an expectation value <P> = 2 p - 1 (twice the Bernoulli one)."""
    return 2 * math.sqrt(math.log(2 / delta) / (2 * shots))


# ------------------------------------- spectral radius above one, certified
def certify_spectral_radius_above_one(Aexact, kmax=400):
    """Aexact: 3x3 list of arb. If |tr(A^k)| > 3 for some k then the spectral
    radius exceeds one, because |tr(A^k)| <= 3 rho(A)^k. Returns the first
    such k (and the certified lower bound of |tr|) or None."""
    P = [[arb(1) if i == j else arb(0) for j in range(3)] for i in range(3)]
    for k in range(1, kmax + 1):
        P = [[sum((Aexact[i][m] * P[m][j] for m in range(3)), arb(0)) for j in range(3)]
             for i in range(3)]
        tr = P[0][0] + P[1][1] + P[2][2]
        if abs(tr).lower() > 3:
            return k, float(abs(tr).lower())
    return None


if __name__ == "__main__":
    import json
    data = os.path.join(HERE, "..", "repo", "data")
    if not os.path.isdir(data):
        data = os.path.join(HERE, "..", "data")
    d = json.load(open(os.path.join(data, "rung2_result.json")))
    p0 = parse_p0(d["p0"])
    A, c = pair_from_p0(p0)
    print("eta %.5f  index(f64) %s  model %s" % (
        fit_eta(A), index_f64(A, c),
        index_f64((1 - fit_eta(A)) * A_ID, (1 - fit_eta(A)) * C_ID)))
    b = bracket(p0, d["shots"], trace=True, nmax=120)
    print("bracket at %d shots: lower %s upper %s blown_at %s  rho in [%.4f, %.4f]"
          % (d["shots"], b["lower"], b["upper"], b["blown_at"], b["rho_min"], b["rho_max"]))
    for row in b["rows"][:40]:
        print("  r=%3d %-3s lmin_mid=% .5f q_hi=% .5f lmin_lo=% .3e lin=%.3e rem=%.3e"
              % (row["r"], row["status"], row["lmin_mid"], row["q_hi"],
                 row["lmin_lo"], row["lin_max"], row["rem_max"]))
