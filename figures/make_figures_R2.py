#!/usr/bin/env python3
"""Paper A, second revision: Figures 3 and 4 (figB1_vzscan.pdf, figB2_correction.pdf),
redrawn from the deposited scan and ledger records with reader-facing labels
in place of the internal names of the first revision (registered V2, ASYM1,
epochs 0, 2, 4, 6). Run from any directory: python3 figures/make_figures_R2.py
Writes the two PDFs next to this script."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
BLUE, VERM, GREEN, INK, MUT = "#0072B2", "#D55E00", "#009E73", "#1a1a1a", "#6B6B6B"
TEXTW = 6.30                                       # text width of the A4 manuscript (inch)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "axes.edgecolor": "#555555",
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
                     "legend.frameon": False})


def jl(name):
    return json.load(open(os.path.join(DATA, name)))


def recess(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, lw=0.4, color="#e2e2e2", zorder=0); ax.set_axisbelow(True)


def arms(d):
    return sorted(d["rows"], key=lambda r: r["applied_deg"])


def hyp(x, p, q, x0):
    return np.sqrt(p ** 2 + (q * (x - x0)) ** 2)


def fithyp(x, y):
    s = least_squares(lambda pp: hyp(x, *pp) - y,
                      [max(y.min(), .1), (y.max() - y.min()) / (x.max() - x.min() + 1e-9) + .1, x[int(np.argmin(y))]],
                      max_nfev=8000)
    return s.x


scan, resc = jl("rung11b_result.json"), jl("rung11b_result_rescan.json")
ctrl, led = jl("rung11b_result_control2122.json"), jl("rung8_ledger.json")

# ---------------- Figure 3: the scan and the control
fig, (axA, axB) = plt.subplots(1, 2, figsize=(TEXTW, 2.45))
r = arms(scan); x = np.array([a["applied_deg"] for a in r]); y = np.array([a["angle_deg"] for a in r])
e = np.array([a["sd_angle"] for a in r])
r2 = arms(resc); x2 = np.array([a["applied_deg"] for a in r2]); y2 = np.array([a["angle_deg"] for a in r2])
e2 = np.array([a["sd_angle"] for a in r2])
xs = np.linspace(x.min() - 0.8, x.max() + 0.8, 400); xs2 = np.linspace(x2.min() - 0.8, x2.max() + 0.8, 400)
axA.plot(xs, hyp(xs, *fithyp(x, y)), color=BLUE, lw=1.0, zorder=2)
axA.errorbar(x, y, yerr=e, fmt="o", ms=4.5, color=BLUE, mfc=BLUE, mec="white", mew=0.7, ecolor=BLUE,
             elinewidth=0.9, capsize=2, zorder=3, label="first job (spans a recalibration)")
axA.plot(xs2, hyp(xs2, *fithyp(x2, y2)), color=VERM, lw=1.0, ls="--", zorder=2)
axA.errorbar(x2, y2, yerr=e2, fmt="s", ms=4.2, color=VERM, mfc="white", mec=VERM, mew=1.1, ecolor=VERM,
             elinewidth=0.9, capsize=2, zorder=3, label="second job")
axA.axvline(0, color=MUT, lw=0.6, ls=":", zorder=1)
axA.annotate("registered\nprediction:\nminimum here", xy=(-2.84, 10.97), xytext=(-8.2, 3.4), fontsize=7, color=MUT,
             ha="left", va="center",
             arrowprops=dict(arrowstyle="->", color=MUT, lw=0.6, connectionstyle="arc3,rad=-0.25"))
axA.set_xlabel(r"angle inserted after each CZ, $k\,\theta_0$  (deg)")
axA.set_ylabel("noise-map rotation angle  (deg)")
axA.set_title(r"(a)  link $(21,36)$, 15 insertions", loc="left", pad=6)
axA.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dcdcdc",
           borderpad=0.5).get_frame().set_linewidth(0.5)
recess(axA); axA.set_ylim(0, 21); axA.set_xlim(-8.6, 13.2)
rc = arms(ctrl); xc = np.array([a["applied_deg"] for a in rc]); yc = np.array([a["angle_deg"] for a in rc])
ec = np.array([a["sd_angle"] for a in rc])
axB.errorbar(xc, yc, yerr=ec, fmt="^", ms=5, color=GREEN, mfc=GREEN, mec="white", mew=0.7, ecolor=GREEN,
             elinewidth=0.9, capsize=2, zorder=3)
axB.plot(xc, yc, color=GREEN, lw=0.9, ls="-.", zorder=2, alpha=0.55)
axB.axhline(yc[1], color=MUT, lw=0.6, ls=":", zorder=1); axB.axvline(0, color=MUT, lw=0.6, ls=":", zorder=1)
a1 = ctrl["verdict"]["asym1"]
axB.text(0.5, 0.06, "signed asymmetry at $|k| = 1$:\n$%+.2f \\pm %.2f$ deg ($%+.1f\\,\\sigma$)"
         % (a1["diff_deg"], a1["sd"], a1["nsigma"]), transform=axB.transAxes, ha="center", fontsize=7, color=INK)
axB.text(0.5, 0.90, "both signs rise together", transform=axB.transAxes, ha="center", fontsize=7, color=MUT)
axB.set_xlabel("angle inserted after each CZ  (deg)"); axB.set_ylabel("noise-map rotation angle  (deg)")
axB.set_title(r"(b)  control: link $(21,22)$, same total phase", loc="left", pad=6)
recess(axB); axB.set_ylim(0, 29); axB.set_xlim(-17, 17)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, "figB1_vzscan.pdf")); plt.close(fig)

# ---------------- Figure 4: the correction held inside the circuit
c_gap = np.mean([(a["eta"] - a["eta_after_rot"]) / a["angle_deg"] ** 2 for a in arms(scan)])
eps_ = [x_ for x_ in led["epochs"] if x_.get("corrected")]
idx = np.arange(len(eps_)); lab = ["%d" % (i + 1) for i in range(len(eps_))]
ip = [x_["index_measured"] for x_ in eps_]; ic = [x_["corrected"]["index_measured"] for x_ in eps_]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.6, 3.6), sharex=True)
wd = 0.34
ax1.bar(idx - wd / 2 - 0.01, ip, wd, color=BLUE, label="plain", zorder=3)
ax1.bar(idx + wd / 2 + 0.01, ic, wd, color=VERM, label="corrected", zorder=3, hatch="///", edgecolor="white", lw=0.0)
for i, (a, b) in enumerate(zip(ip, ic)):
    ax1.text(i - wd / 2 - 0.01, a + 0.15, str(a), ha="center", fontsize=7, color=INK)
    ax1.text(i + wd / 2 + 0.01, b + 0.15, str(b), ha="center", fontsize=7, color=INK)
ax1.set_ylabel("index of the measured pair")
ax1.set_title(r"(a)  correction of $+8.52$ deg per gate, held fixed", loc="left", pad=5)
ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
           edgecolor="#dcdcdc").get_frame().set_linewidth(0.5)
recess(ax1); ax1.set_ylim(0, 16.5)
d_obs = np.array([x_["eta"] - x_["corrected"]["eta"] for x_ in eps_])
d_rot = np.array([c_gap * (x_["angle_deg"] ** 2 - x_["corrected"]["angle_deg"] ** 2) for x_ in eps_])
ax2.bar(idx, d_rot, 0.55, color=GREEN, label="rigid rotation removed", zorder=3)
ax2.bar(idx, d_obs - d_rot, 0.55, bottom=d_rot + 0.0016, color=VERM, zorder=3,
        label=r"remainder: fall in $\eta'$", hatch="///", edgecolor="white", lw=0.0)
for i, (o, rr) in enumerate(zip(d_obs, d_rot)):
    ax2.text(i, rr / 2, "%.0f%%" % (100 * rr / o), ha="center", va="center", fontsize=7, color="white")
    ax2.text(i, rr + (o - rr) / 2, "%.0f%%" % (100 * (o - rr) / o), ha="center", va="center", fontsize=7, color="white")
ax2.set_ylabel(r"fall in $\eta$"); ax2.set_xlabel("in-loop job"); ax2.set_xticks(idx); ax2.set_xticklabels(lab)
ax2.set_title(r"(b)  decomposition of the fall in $\eta$", loc="left", pad=5)
ax2.legend(loc="upper right", ncol=1, frameon=True, facecolor="white", framealpha=0.95,
           edgecolor="#dcdcdc").get_frame().set_linewidth(0.5)
recess(ax2); ax2.set_ylim(0, 0.163)
fig.tight_layout(h_pad=1.4)
fig.savefig(os.path.join(HERE, "figB2_correction.pdf")); plt.close(fig)
print("figB1_vzscan.pdf and figB2_correction.pdf written; rotation share %s" % np.round(100 * d_rot / d_obs).tolist())
