#!/usr/bin/env python3
"""
Paper A, revision 1: figures 1 and 2, regenerated from the deposited JSONs and
from data/paperA_tables.json and data/paperA_revision.json.

Fig. 1  (a) index of the contracted pair against the contraction for the five
            operating points; (b) certified brackets against shots for the
            simulated pair with implemented index 46 (two-sided).
Fig. 2  (a) the certified bracket at the measured operating point against
            shots, with the index range spanned by explicit pairs of the
            confidence box; (b) bias and scatter of lambda_min at the crossing
            round under resampling.
Every plotted endpoint is asserted against the JSONs.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
if not os.path.isdir(DATA):
    DATA = os.path.join(HERE, "..", "repo", "data")
OUTDIR = os.path.join(HERE, "..", "tex") if os.path.isdir(os.path.join(HERE, "..", "tex")) else HERE

S = json.load(open(os.path.join(DATA, "sensitivity_register2_f64.json")))
HW = json.load(open(os.path.join(DATA, "rung2_result.json")))
T = json.load(open(os.path.join(DATA, "paperA_tables.json")))
RV = json.load(open(os.path.join(DATA, "paperA_revision.json")))

ORDER = ["SCAN4-TR1 floor28", "PROBE60-TR1 floor60", "QC1 floor81", "QR1 floor89", "D3 floor109"]
COL = {"SCAN4-TR1 floor28": "#0072B2", "PROBE60-TR1 floor60": "#E69F00",
       "QC1 floor81": "#009E73", "QR1 floor89": "#56B4E9", "D3 floor109": "#CC79A7"}
NAME = {"SCAN4-TR1 floor28": "P1", "PROBE60-TR1 floor60": "P2", "QC1 floor81": "P3",
        "QR1 floor89": "P4", "D3 floor109": "P5"}
t = S["targets"]
assert t["QR1 floor89"]["n_ideal"] == 88 and t["D3 floor109"]["n_ideal"] == 107
assert HW["implemented_index"] == 11 and HW["model_index"] == 10 and HW["shots"] == 4096
rows = {r["shots"]: r for r in T["table_affine"] if r["eps"] == 1e-3}
assert rows[10**6]["balls"][0] == 19 and rows[10**6]["affine"][0] == 37
assert rows[10**9]["affine"] == [45, 47] and rows[10**6]["implemented"] == 46

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5,
                     "legend.fontsize": 8, "pdf.fonttype": 42})


def style(ax):
    ax.grid(True, which="major", color="0.88", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ============================================================== figure 1
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 3.2))
style(axA); style(axB)
for tag in ORDER:
    d = t[tag]
    e = np.array([p[0] for p in d["curve"]]); n = np.array([p[1] for p in d["curve"]], float)
    m = n > 0
    axA.step(e[m], n[m], where="post", color=COL[tag], lw=1.6)
    axA.text(1.15e-5, d["n_ideal"], f"{NAME[tag]}: $n(0)={d['n_ideal']}$", fontsize=7.5,
             color=COL[tag], va="center", ha="left", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
axA.plot([HW["eta"]], [HW["implemented_index"]], marker="*", ms=13, color="#14191D", mec="white",
         mew=0.6, ls="none", zorder=7)
axA.annotate("hardware run at P4\nmeasured pair: 11\nisotropic model, same $\\eta$: 10",
             xy=(HW["eta"] * 0.90, HW["implemented_index"] - 0.3), xytext=(1.3e-4, 10), ha="left",
             va="center", fontsize=7.5, color="0.15", bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.3),
             arrowprops=dict(arrowstyle="-", color="0.55", lw=0.8, shrinkB=3))
axA.set_xscale("log"); axA.set_xlim(1e-5, 0.35); axA.set_ylim(0, 115)
axA.set_xlabel(r"contraction $\eta$ of the affine pair")
axA.set_ylabel(r"index $n_{\mathrm{idx}}$ of the contracted pair")
axA.set_title("(a) five operating points", loc="left")

shots = sorted(rows)
bl = [rows[s]["balls"][0] for s in shots]
al = [rows[s]["affine"][0] for s in shots]
au = [rows[s]["affine"][1] for s in shots]
axB.axhline(46, color="0.25", lw=1.0, ls=(0, (4, 3)))
axB.text(1.25e5, 47.3, "implemented index 46", fontsize=8, color="0.25")
axB.plot(shots, bl, "o-", color="#0072B2", lw=1.5, ms=5, label="independent balls, lower end")
axB.plot(shots, al, "s-", color="#D55E00", lw=1.5, ms=5, label="affine propagation, lower end")
su = [s for s, u in zip(shots, au) if u is not None]
uu = [u for u in au if u is not None]
axB.plot(su, uu, "v--", color="#D55E00", lw=1.2, ms=5, mfc="white", label="affine propagation, upper end")
axB.fill_between(su, [rows[s]["affine"][0] for s in su], uu, color="#D55E00", alpha=0.10, lw=0)
bu = [(s, rows[s]["balls"][1]) for s in shots if rows[s]["balls"][1] is not None]
if bu:
    axB.plot([x for x, _ in bu], [y for _, y in bu], "^", color="#0072B2", ms=5, mfc="white",
             ls="none", label="independent balls, upper end")
axB.set_xscale("log"); axB.set_xlim(6e4, 2e9); axB.set_ylim(0, 64)
axB.set_xlabel(r"shots per setting (joint confidence $1-10^{-3}$)")
axB.set_ylabel("certified ends of the bracket")
axB.set_title(r"(b) simulated pair, $n_{\mathrm{idx}}=46$", loc="left")
axB.legend(loc="lower right", frameon=False, handlelength=2.2)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUTDIR, "figA1_ruler.pdf")); fig.savefig(os.path.join(OUTDIR, "figA1_ruler.png"), dpi=200)

# ============================================================== figure 2
R3 = RV["R3_shots_to_close"]["rows"]
R6 = RV["R6_bias"]["baseline"]
assert R3[0]["shots"] == 4096 and R3[0]["certified_lower"] == 4 and R3[0]["certified_upper"] is None
assert RV["R2_noncontractive_corner"]["certified_spectral_radius_above_one"] is True
assert R6["index_true"] == 11
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 3.2))
style(axA); style(axB)
N = [r["shots"] for r in R3]
lo = [r["certified_lower"] for r in R3]
YMAX = 36
axA.axhline(11, color="0.25", lw=1.0, ls=(0, (4, 3)))
axA.text(1.2e9, 8.4, "point estimate 11", fontsize=8, color="0.25", ha="right")
bmin = [r["box_min_index"] for r in R3]
bmax = [r["box_max_index"] if r["box_max_index"] is not None else YMAX + 5 for r in R3]
axA.fill_between(N, bmin, bmax, color="0.75", alpha=0.45, lw=0, step=None,
                 label="index range of explicit pairs in the box")
axA.plot(N, lo, "s-", color="#D55E00", lw=1.5, ms=5, label="certified lower end")
nu = [(r["shots"], r["certified_upper"]) for r in R3 if r["certified_upper"] is not None]
axA.plot([x for x, _ in nu], [y for _, y in nu], "v--", color="#D55E00", lw=1.2, ms=5, mfc="white",
         label="certified upper end")
axA.annotate("no certified upper end\nbelow $2.6\\times10^{5}$ shots", xy=(2.3e4, 19.0), fontsize=7.5,
             color="#D55E00", ha="center")
axA.plot([4096], [4], marker="*", ms=12, color="#14191D", mec="white", mew=0.6, ls="none", zorder=6)
axA.annotate("the run:\n$n_{\\mathrm{idx}} > 4$", xy=(4096, 4), xytext=(6.0e3, 1.2), fontsize=7.5, color="0.15")
axA.set_xscale("log"); axA.set_xlim(3e3, 1.5e9); axA.set_ylim(0, YMAX)
axA.set_xlabel("shots per setting at the measured operating point")
axA.set_ylabel("index")
axA.set_title("(a) what the bracket costs on hardware", loc="left")
axA.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.5)

Nb = np.array([r["shots"] for r in R6["rows"]], float)
bias = np.array([-r["bias"] for r in R6["rows"]])
sd = np.array([r["lmin_sd"] for r in R6["rows"]])
margin = R6["rows"][0]["lmin_true"]
# least squares through the origin in 1/N (bias) and in N^-1/2 (scatter)
b_fit = float(np.sum(bias / Nb) / np.sum(1 / Nb ** 2)); s_fit = float(np.sum(sd / np.sqrt(Nb)) / np.sum(1 / Nb))
se = np.array([r["se_of_bias"] for r in R6["rows"]])
keep = bias > 3 * se
xx = np.array([6e2, 2e6])
axB.plot(xx, s_fit / np.sqrt(xx), color="#0072B2", lw=1.0, alpha=0.6)
axB.plot(xx, b_fit / xx, color="#D55E00", lw=1.0, alpha=0.6)
axB.plot(Nb, sd, "o", color="#0072B2", ms=5, label=r"scatter of $\lambda_{\min}(H_{11})$, $\propto N^{-1/2}$")
axB.errorbar(Nb[keep], bias[keep], yerr=se[keep], fmt="s", color="#D55E00", ms=5, capsize=2, lw=0.8,
             label=r"downward bias of its mean, $\propto N^{-1}$")
axB.axhline(margin, color="0.25", lw=1.0, ls=(0, (4, 3)))
axB.text(7e2, margin * 1.18, "margin of the measured pair at round 11", fontsize=7.5, color="0.25")
for r in R6["rows"]:
    if r["shots"] in (1024, 4096, 65536, 1048576):
        axB.annotate("%.0f%%" % (100 * r["p_above"]), xy=(r["shots"], r["lmin_sd"]), xytext=(0, 6),
                     textcoords="offset points", fontsize=7.5, ha="center", color="#0072B2")
axB.set_xscale("log"); axB.set_yscale("log"); axB.set_xlim(6e2, 2e6); axB.set_ylim(3e-6, 6e-2)
axB.set_xlabel("shots per setting")
axB.set_ylabel(r"$\lambda_{\min}(H_{11})$: scatter and bias")
axB.set_title("(b) bias of the point estimate", loc="left")
axB.legend(loc="lower left", frameon=False, fontsize=7.5)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUTDIR, "figA2_hardware.pdf")); fig.savefig(os.path.join(OUTDIR, "figA2_hardware.png"), dpi=200)
print("wrote figA1_ruler and figA2_hardware; bias coefficient b = %.2f, scatter coefficient = %.3f" % (b_fit, s_fit))
