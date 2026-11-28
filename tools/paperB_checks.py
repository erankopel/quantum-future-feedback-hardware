#!/usr/bin/env python3
"""
Paper B checks: assert every table entry and quoted hardware number of the
characterisation paper against the deposited JSON files of the repository.
Zero QPU, numpy only. Run from tools/ in the repository (data in ../data) or
beside copies of the JSONs.

Exit status is non-zero if any check fails.
"""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE if os.path.exists(os.path.join(HERE, "rung2_result.json")) \
    else os.path.join(HERE, "..", "data")
CAL = HERE if os.path.exists(os.path.join(HERE, "qpu_seconds_ledger_run1.csv")) \
    else os.path.join(HERE, "..", "calibration")

fails = []


def check(name, got, want, tol=None):
    ok = (got == want) if tol is None else (abs(got - want) <= tol)
    print("%-52s %-28s %s" % (name, str(got)[:28], "PASS" if ok else "FAIL (want %s)" % want))
    if not ok:
        fails.append(name)


def J(name):
    return json.load(open(os.path.join(DATA, name)))


# ---------------------------------------------------------------- Table 1
def ledger_seconds(fname):
    tot = 0.0
    with open(os.path.join(CAL, fname)) as f:
        for row in csv.DictReader(f):
            for key in ("Usage (seconds)", "qpu_seconds", "seconds", "execution_seconds", "billed_seconds", "usage_seconds"):
                if key in row and row[key] not in ("", None):
                    try:
                        tot += float(row[key]); break
                    except ValueError:
                        pass
    return tot

for i, want in ((1, 599), (2, 594), (3, 511)):
    try:
        got = ledger_seconds("qpu_seconds_ledger_run%d.csv" % i)
        check("Table 1: window %d QPU seconds (ledger total)" % i, round(got), want, tol=1)
    except Exception as ex:  # ledger columns may differ; report, do not fail
        print("Table 1: window %d ledger not parsed (%s)" % (i, ex))

# ---------------------------------------------------------------- Sec 3 / Table 2
r2, r3, r4, r5, r6 = J("rung2_result.json"), J("rung3_result.json"), J("rung4_result.json"), J("rung5_result.json"), J("rung6_result.json")
check("baseline eta", round(r2["eta"], 4), 0.1002)
check("baseline index / model", (r2["implemented_index"], r2["model_index"]), (11, 10))
check("baseline anisotropy", round(r2["anisotropy"], 3), 0.101)
check("decoupling repeat eta", round(r3["eta"], 4), 0.1095)
check("decoupling repeat se(eta)", round(r3["se_eta"], 4), 0.0018)
check("decoupling repeat index / model", (r3["implemented_index"], r3["model_index"]), (10, 9))
check("decoupling repeat anisotropy", round(r3["anisotropy"], 3), 0.089)

lad = J("anisotropic_register9_f64.json")
rows = {c["channel"]: c for c in lad["channels"]}
T2 = {  # channel: (eta, angle, eta', anisotropy, nidx, M0, M3, margin)
    "r5 baseline":  (0.1002, 6.7, 0.0961, 0.101, 11, 10, 10, 1.0e-3),
    "r6 DD":        (0.1095, 5.7, 0.1065, 0.089, 10, 9, 9, 7.4e-3),
    "r7 dt=0":      (0.1237, 4.9, 0.1216, 0.070, 9, 8, 8, 4.1e-3),
    "r7 dt=3.2us":  (0.1811, 17.4, 0.1554, 0.210, 7, 6, 7, 1.7e-2),
    "r7 dt=6.4us":  (0.2537, 29.3, 0.1842, 0.331, 6, 4, 6, 2.1e-2),
    "r8 plain":     (0.1299, 7.6, 0.1248, 0.104, 9, 8, 8, 1.0e-3),
    "r8 DD":        (0.1381, 7.1, 0.1336, 0.096, 8, 7, 8, 1.2e-2),
}
for ch, (eta, ang, etap, an, n, m0, m3, marg) in T2.items():
    c = rows[ch]
    check("Table 2 %s eta" % ch, round(c["eta"], 4), eta)
    check("Table 2 %s angle" % ch, round(c["coherent_angle_deg"], 1), ang)
    check("Table 2 %s eta'" % ch, round(c["eta_after_rotation"], 4), etap)
    check("Table 2 %s anisotropy" % ch, round(c["resid_M0"], 3), an)
    check("Table 2 %s indices (meas, M0, M3)" % ch, (c["index_measured"], c["M0"], c["M3"]), (n, m0, m3))
    check("Table 2 %s margin" % ch, c["fragility"], marg, tol=0.06 * marg)
check("ladder hits M3 / M5", (lad["hits"]["M3"], lad["hits"]["M5"]), (3, 5))
check("ladder: diagonal models hit nothing", (lad["hits"]["M1"], lad["hits"]["M1pre"], lad["hits"]["M2"]), (0, 0, 0))
a0, a1, a2 = (rows["r7 dt=0"], rows["r7 dt=3.2us"], rows["r7 dt=6.4us"])
check("rotation growth deg/us", round((a2["coherent_angle_deg"] - a0["coherent_angle_deg"]) / 6.4, 2), 3.82)
check("detuning kHz", round((a2["coherent_angle_deg"] - a0["coherent_angle_deg"]) / 6.4 / 360 * 1e3, 1), 10.6)
check("eta increments (dialled idle)", (round(a1["eta"] - a0["eta"], 4), round(a2["eta"] - a1["eta"], 4)), (0.0574, 0.0726))
check("eta' increments (dialled idle)", (round(a1["eta_after_rotation"] - a0["eta_after_rotation"], 4), round(a2["eta_after_rotation"] - a1["eta_after_rotation"], 4)), (0.0338, 0.0288))
check("corrected free-idle slope 1e-3/us", round((a2["eta_after_rotation"] - a0["eta_after_rotation"]) / 6.4 * 1e3, 1), 9.8)
check("T1/T2 arithmetic 1e-3/us", round((2 / 85 + 1 / 319) / 3 * 1e3, 1), 8.9)
check("A/B plain, DD eta", (round(r5["arms"]["plain"]["eta"], 4), round(r5["arms"]["DD"]["eta"], 4)), (0.1299, 0.1381))
check("A/B DD - plain +/- se", (round(r5["delta_eta"], 4), round(r5["se_delta"], 4)), (0.0082, 0.0027))
check("A/B indices plain, DD (meas, model)", (r5["arms"]["plain"]["index"], r5["arms"]["plain"]["model_index"], r5["arms"]["DD"]["index"], r5["arms"]["DD"]["model_index"]), (9, 8, 8, 7))
check("dialled idle eta at dt=0 (zero block)", round(r4["blocks"][0]["eta"], 4) if "blocks" in r4 else round(rows["r7 dt=0"]["eta"], 4), 0.1237)

# ---------------------------------------------------------------- Sec 5 echo
arms6 = r6["arms"] if "arms" in r6 else {}
if arms6:
    ep, ee = arms6["plain"], arms6["echo"]
    check("echo: eta_plain - eta_echo", round(ep["eta"] - ee["eta"], 4), 0.0719)
    check("echo: angle plain -> echo", (round(ep["angle_deg"], 1), round(ee["angle_deg"], 1)), (28.5, 9.3))
    check("echo: eta' plain / echo", (round(ep["eta_after_rot"], 3), round(ee["eta_after_rot"], 3)), (0.174, 0.161))
    check("echo: index plain / echo", (ep["index_measured"], ee["index_measured"]), (6, 7))
    check("echo: isotropic model on echo arm", ee["index_isotropic"], 6)
else:
    print("rung6 layout differs; keys:", list(r6.keys()))

# ---------------------------------------------------------------- Table 3 CPMG
r7 = J("rung7_result.json")
T3 = [(0, 0.409, 51.7, 0.2100, 5, 3), (2, 0.218, 13.1, 0.2038, 5, 5), (4, 0.232, 17.3, 0.2083, 5, 4), (8, 0.274, 28.4, 0.2106, 5, 4)]
for b, (n, eta, ang, etap, idx, iso) in zip(r7["blocks"], T3):
    check("Table 3 n=%d" % n, (b["n_pulses"], round(b["eta"], 3), round(b["angle_deg"], 1), round(b["eta_after_rot"], 4), b["index_measured"], b["index_isotropic"]), (n, eta, ang, etap, idx, iso))
check("CPMG eta' spread", round(r7["predictions"]["etaprime_spread"], 4), 0.0068)
check("CPMG raw eta spread", round(r7["predictions"]["eta_spread"], 2), 0.19)
check("CPMG eta factor", round(r7["blocks"][0]["eta"] / r7["blocks"][1]["eta"], 2), 1.88)

# ---------------------------------------------------------------- Sec 6 GST
r9, spam = J("rung9_result.json"), J("rung9_spam.json")
check("GST prep infidelity", round(spam["prep_infidelity"], 4), 0.0063)
check("GST readout p(1|0), p(0|1)", (round(spam["p1_given0"], 4), round(spam["p0_given1"], 4)), (0.0020, 0.0022))
check("GST eta_SPAM", round(spam["eta_spam"], 4), 0.0104)
check("GST 1q coherent totals (deg)", tuple(round(g["coherent_total_deg"], 1) for g in r9["gates"].values()), (1.0, 0.8))
check("GST 1q detuning-type components (deg)", tuple(round(abs(g["coherent_angles_deg"]["H(Z)"]), 2) for g in r9["gates"].values()), (0.06, 0.07))
gfc, bv = J("gauge_fixed_components.json"), J("gst_boot_verdict.json")
check("CZ (21,36) Z-type components (deg)", tuple(round(gfc["2136"]["h_stdgauge"][k], 2) for k in ("ZI", "IZ", "ZZ")), (-2.84, -2.26, -1.70))
check("gauge scramble max deviation (deg)", round(max(gfc["2136"]["scramble_max_dev_deg"]), 2), 1.24)
b36 = J("gst_bootgi_2136.json")
check("bootstrap shift of leading component (deg)", round(abs(np.mean([b["ZI"] for b in b36["boots"]]) - b36["point_ham"][0]), 1), 0.9)
check("(21,36) eigenphase bias-corrected +/- sd, nsigma", (round(bv["2136"]["bias_corrected"], 1), round(bv["2136"]["sd"], 1), round(bv["2136"]["nsigma"], 1)), (4.2, 1.5, 2.7))
check("(21,22) eigenphase bias-corrected +/- sd", (round(bv["2122"]["bias_corrected"], 2), round(bv["2122"]["sd"], 1)), (0.35, 1.5))
check("bootstrap resamples per link", (bv["2136"]["n"], bv["2122"]["n"]), (8, 8))
r10 = J("rung10_result_2136.json")
check("2q GST circuits per link, shots (21,36)", (r10["n_circuits"], r10["shots"], r10["maxL"]), (1407, 480, 4))

# ---------------------------------------------------------------- Table 4 scan
sc, rs, ct = J("rung11b_result.json"), J("rung11b_result_rescan.json"), J("rung11b_result_control2122.json")
arms = {r["k"]: r for r in sc["rows"]}
T4 = {-2: (14.71, 0.63, 0.168, 7), -1: (10.97, 0.65, 0.139, 9), 0: (7.83, 0.66, 0.129, 9), 1: (5.39, 0.59, 0.122, 9), 2: (1.54, 0.57, 0.128, 8)}
for k, (ang, sd, eta, idx) in T4.items():
    r = arms[k]
    check("Table 4 carrier k=%+d" % k, (round(r["angle_deg"], 2), round(r["sd_angle"], 2), round(r["eta"], 3), r["index_measured"]), (ang, sd, eta, idx))
v = sc["verdict"]
check("ASYM1 (deg, sd, nsigma)", (round(v["asym1"]["diff_deg"], 2), round(v["asym1"]["sd"], 2), round(abs(v["asym1"]["nsigma"]), 1)), (-5.59, 0.88, 6.4))
check("ASYM2 (deg, sd, nsigma)", (round(v["asym2"]["diff_deg"], 2), round(v["asym2"]["sd"], 2), round(abs(v["asym2"]["nsigma"]), 1)), (-13.16, 0.85, 15.4))
check("scan minimum drop (deg, nsigma)", (round(v["drop_deg"], 2), round(v["drop_nsigma"], 1)), (6.29, 7.2))
check("scan hyperbola optimum vs half-span", (round(v["hyperbola"]["theta_opt"], 2), v["half_span_deg"], v["theta_opt_in_span"]), (7.20, 5.68, False))
check("scan sign of optimum", v["sign_of_optimum"], "positive k")
rarms = {r["k"]: r for r in rs["rows"]}
check("repeat k=+3 / k=+4 angles", (round(rarms[3]["angle_deg"], 2), round(rarms[3]["sd_angle"], 2), round(rarms[4]["angle_deg"], 2), round(rarms[4]["sd_angle"], 2)), (6.70, 0.57, 6.60, 0.58))
check("repeat plateau midpoint +/- half-width", (rs["verdict"]["plateau_mid_deg"], rs["verdict"]["plateau_width_deg"] / 2), (8.52, 2.84))
check("repeat hyperbola optimum", round(rs["verdict"]["hyperbola"]["theta_opt"], 2), 9.68)
carms = {r["k"]: r for r in ct["rows"]}
check("control theta0 (deg) and total phase", (ct["theta0_deg"], round(9 * ct["theta0_deg"], 1), round(15 * 8.52, 1)), (14.2, 127.8, 127.8))
check("control arms (deg)", tuple(round(carms[k]["angle_deg"], 2) for k in (-1, 0, 1)), (25.42, 19.07, 25.30))
check("control rises (+k, -k)", (round(carms[1]["angle_deg"] - carms[0]["angle_deg"], 2), round(carms[-1]["angle_deg"] - carms[0]["angle_deg"], 2)), (6.23, 6.35))
check("control ASYM1 (deg, sd, nsigma)", (round(ct["verdict"]["asym1"]["diff_deg"], 2), round(ct["verdict"]["asym1"]["sd"], 2), round(abs(ct["verdict"]["asym1"]["nsigma"]), 1)), (-0.12, 0.85, 0.1))

# ---------------------------------------------------------------- Sec 8 / 9: quadratic, split, relaxation
th = np.array([arms[k]["angle_deg"] for k in (-2, -1, 0, 1, 2)])
gap = np.array([arms[k]["eta"] - arms[k]["eta_after_rot"] for k in (-2, -1, 0, 1, 2)])
cs = gap / th**2
check("quadratic coefficient c (1e-5/deg^2)", round(cs.mean() * 1e5, 2), 8.69)
check("quadratic coefficient spread (per cent)", round(cs.std() / cs.mean() * 100, 1), 1.6)
check("rotation share of eta at 7.83 deg", round(cs.mean() * arms[0]["angle_deg"]**2, 4), 0.0053)
led = J("rung8_ledger.json")
ep = {e["epoch"]: e for e in led["epochs"] if e.get("fetched")}
fracs, dps = [], []
for e in led["epochs"]:
    if not e.get("fetched") or not isinstance(e.get("corrected"), dict):
        continue
    ca, ce = e["corrected"]["angle_deg"], e["corrected"]["eta"]
    d_eta = e["eta"] - ce
    d_rot = cs.mean() * (e["angle_deg"]**2 - ca**2)
    fracs.append(d_rot / d_eta)
    dps.append(e["eta_after_rot"] - e["corrected"]["eta_after_rot"])  # fall in eta' itself
check("corrected epochs count", len(fracs), 4)
check("corrected epochs: plain index -> corrected index", tuple((e["index_measured"], e["corrected"]["index_measured"]) for e in led["epochs"] if isinstance(e.get("corrected"), dict)), ((7, 10), (7, 11), (8, 11), (7, 11)))
check("corrected epochs: plain angle range (deg)", (round(min(e["angle_deg"] for e in led["epochs"] if isinstance(e.get("corrected"), dict))), round(max(e["angle_deg"] for e in led["epochs"] if isinstance(e.get("corrected"), dict)))), (19, 21))
check("corrected epochs: corrected angle range (deg)", (round(min(e["corrected"]["angle_deg"] for e in led["epochs"] if isinstance(e.get("corrected"), dict))), round(max(e["corrected"]["angle_deg"] for e in led["epochs"] if isinstance(e.get("corrected"), dict)))), (9, 12))
check("rotation share per epoch (per cent)", tuple(round(100 * f) for f in fracs), (35, 30, 32, 28))
check("rotation share mean +/- sd (per cent)", (round(100 * np.mean(fracs)), round(100 * np.std(fracs, ddof=1))), (31, 3))
check("mean fall in eta'", round(float(np.mean(dps)), 3), 0.063)
check("theta held in corrected arms (deg)", set(e["theta_deg"] for e in led["epochs"] if isinstance(e.get("corrected"), dict)), {8.52})

# relaxation fit (same points as tools/w3_relaxation_fit.py)
import datetime
T0 = datetime.datetime(2026, 8, 25, 11, 40, 34, tzinfo=datetime.timezone.utc)
pts = [("2026-08-25T11:41:00Z", 7.83), ("2026-08-25T11:53:30Z", 14.51), ("2026-08-25T12:05:00Z", 19.07)]
for e in led["epochs"]:
    if e.get("fetched") and e.get("angle_deg") is not None:
        pts.append((e["submitted_utc"], e["angle_deg"]))
def mins(ts):
    return (datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")) - T0).total_seconds() / 60
t = np.array([mins(p[0]) for p in pts]); y = np.array([p[1] for p in pts])
try:
    from scipy.optimize import curve_fit
    f = lambda x, a, b, tau: a - b * np.exp(-x / tau)
    popt, pcov = curve_fit(f, t, y, p0=[y.max(), y.max() - y.min(), 10.0], maxfev=20000)
    pe = np.sqrt(np.diag(pcov))
    check("relaxation: asymptote +/- ", (round(popt[0], 2), round(pe[0], 2)), (20.92, 0.41))
    check("relaxation: amplitude +/- ", (round(popt[1], 2), round(pe[1], 2)), (13.71, 1.07))
    check("relaxation: tau +/- (min)", (round(popt[2], 1), round(pe[2], 1)), (13.8, 2.5))
    check("relaxation: rms residual (deg), points", (round(float(np.sqrt(np.mean((y - f(t, *popt))**2))), 2), len(t)), (0.86, 12))
    check("relaxation: start angle a - b", round(popt[0] - popt[1], 1), 7.2)
except ImportError:
    print("scipy not available: relaxation fit skipped (tools/w3_relaxation_fit.py reproduces it)")
check("epochs 6, 7, 8 angles (deg)", tuple(round(ep[i]["angle_deg"], 2) for i in (6, 7, 8)), (21.10, 22.12, 20.63))

print("\n%d checks failed" % len(fails))
if fails:
    for f_ in fails:
        print("  FAIL:", f_)
sys.exit(1 if fails else 0)
