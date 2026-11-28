#!/usr/bin/env python3
"""
Paper A, revision 1: regenerate the certified tables on simulated counts
(Hoeffding against Clopper-Pearson; the exchange rate; the affine propagation)
from the stored simulated click probabilities, with two-sided brackets, and
check every lower end against the files deposited with the first submission.

Reads  data/sim_probabilities.json (written by sim_probs.py; needs no simulator),
       ../data/budget_register3.json, ../data/affine_register4.json
Writes data/paperA_tables.json. Exits non-zero if a deposited number fails to
reproduce.
"""
import os, sys, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paperA_cert as C

DATA = os.path.join(HERE, "..", "data")
if not os.path.isdir(DATA):
    DATA = os.path.join(HERE, "..", "repo", "data")
SIM = os.path.join(DATA, "sim_probabilities.json")
if not os.path.isfile(SIM):
    SIM = os.path.join(HERE, "sim_probabilities.json")
sim = json.load(open(SIM))
dep3 = {(r["eps"], r["shots"]): r for r in json.load(open(os.path.join(DATA, "budget_register3.json")))["rows"]}
dep4 = {(r["eps"], r["shots"]): r for r in json.load(open(os.path.join(DATA, "affine_register4.json")))["rows"]}
alpha = C.DELTA / C.NS
ok = True
out = dict(delta=C.DELTA, qiskit=sim["qiskit"], qiskit_aer=sim["qiskit_aer"])


def P(eps):
    return C.parse_p0(sim["levels"]["%g" % eps]["p0"])


# ---- consistency check G2: vanishing radius reproduces the implemented index
g2 = {}
for eps in (3e-3, 1e-3, 1e-4):
    p0 = P(eps); A, c = C.pair_from_p0(p0)
    n = C.index_f64(A, c)
    b = C.bracket(p0, 10**15, nmax=200, verified=False)
    g2["%g" % eps] = dict(implemented=n, affine=(b["lower"], b["upper"]))
    assert b["lower"] == n - 1 and b["upper"] == n, "G2 failed at eps %g" % eps
out["G2"] = g2
print("G2 passed:", g2)

# ---- Table: Hoeffding against Clopper-Pearson (independent balls)
t2 = []
for eps, shots_list in ((3e-3, (10**6, 10**8)), (1e-3, (10**6, 10**7, 10**8)), (1e-4, (10**7, 10**8))):
    p0 = P(eps); A0, c0 = C.pair_from_p0(p0); n = C.index_f64(A0, c0)
    for shots in shots_list:
        A, c, A_rad, c_rad = C.pair_and_radii(p0, shots, alpha)
        cp = C.bracket_balls(A, c, A_rad, c_rad, two_sided=False)
        rh = C.hoeffding_radius(shots)
        hf = C.bracket_balls(A, c, np.full((3, 3), rh), np.full(3, rh), two_sided=False)
        d = dep3[(eps, shots)]
        good = (cp["lower"] == d["cp_lower"]) and (hf["lower"] == d["hoeffding_lower"])
        ok &= good
        t2.append(dict(eps=eps, shots=shots, implemented=n, hoeffding_lower=hf["lower"],
                       cp_lower=cp["lower"], deposit=(d["hoeffding_lower"], d["cp_lower"]), reproduces=good))
        print("T2 eps %.0e shots %.0e (%d): Hoeffding >%d  CP >%d  deposit (%d, %d) %s"
              % (eps, shots, n, hf["lower"], cp["lower"], d["hoeffding_lower"], d["cp_lower"], "OK" if good else "MISMATCH"))
out["table_estimator"] = t2

# ---- Table: exchange rate at eps = 1e-3 (uniform radius on all twelve entries)
t3 = []
p0 = P(1e-3); A, c = C.pair_from_p0(p0)
published = {1e-2: 10, 3e-3: 19, 1e-3: 29, 3e-4: 38, 1e-4: 42, 3e-5: 44, 3e-6: 45}
for rad in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
    b = C.bracket_balls(A, c, np.full((3, 3), rad), np.full(3, rad), two_sided=True, nmax=200)
    shots_equiv = 2 * math.log(2 / C.DELTA) / rad ** 2     # from rad = 2 sqrt(ln(2/delta)/2N)
    row = dict(radius=rad, lower=b["lower"], upper=b["upper"], hoeffding_shots=shots_equiv)
    if rad in published:
        row["published_lower"] = published[rad]
        row["reproduces"] = (b["lower"] == published[rad])
        ok &= row["reproduces"]
    t3.append(row)
    print("T3 radius %.0e: (%s, %s]  shots %.2e  %s" % (rad, b["lower"], b["upper"], shots_equiv,
          ("OK" if row.get("reproduces", True) else "MISMATCH vs %s" % published.get(rad))))
out["table_exchange"] = t3

# ---- Table: the affine propagation against the balls, two-sided
t4 = []
for eps in (3e-3, 1e-3, 1e-4):
    p0 = P(eps); A0, c0 = C.pair_from_p0(p0); n = C.index_f64(A0, c0)
    for shots in (10**5, 10**6, 10**7, 10**8, 10**9):
        A, c, A_rad, c_rad = C.pair_and_radii(p0, shots, alpha)
        bb = C.bracket_balls(A, c, A_rad, c_rad, two_sided=True, nmax=300)
        e_only = C.bracket(p0, shots, nmax=300, verified=False, norm_rem=False)
        both = C.bracket(p0, shots, nmax=300, verified=False, norm_rem=True)
        d = dep4[(eps, shots)]
        good = (bb["lower"] == d["ball_lower"]) and (e_only["lower"] == d["affine_lower"])
        ok &= good
        assert both["lower"] >= e_only["lower"]
        assert both["lower"] < n and (both["upper"] is None or both["upper"] >= n)
        t4.append(dict(eps=eps, shots=shots, implemented=n,
                       balls=(bb["lower"], bb["upper"]),
                       affine_entrywise=(e_only["lower"], e_only["upper"]),
                       affine=(both["lower"], both["upper"]),
                       gain_lower=both["lower"] - bb["lower"],
                       deposit=(d["ball_lower"], d["affine_lower"]), reproduces=good))
        print("T4 eps %.0e shots %.0e (%d): balls (%s, %s]  affine entrywise (%s, %s]  affine (%s, %s]  deposit (%d, %d) %s"
              % (eps, shots, n, bb["lower"], bb["upper"], e_only["lower"], e_only["upper"],
                 both["lower"], both["upper"], d["ball_lower"], d["affine_lower"], "OK" if good else "MISMATCH"))
out["table_affine"] = t4
out["all_deposited_numbers_reproduce"] = bool(ok)
json.dump(out, open(os.path.join(DATA, "paperA_tables.json"), "w"), indent=1)
print("all deposited numbers reproduce:", ok)
sys.exit(0 if ok else 1)
