# quantum-future-feedback-hardware

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22099859.svg)](https://doi.org/10.5281/zenodo.22099859)

Code, count data, pre-registered plans and machine-checkable gates for the
hardware campaigns of the future-referential feedback series.

> **Certified entanglement-breaking index of a repeated-interaction channel
> from single-round tomography**
> Eran Kopel (Tel Aviv University), submitted to *Physica Scripta*
> (manuscript PHYSSCR-157679, revision 2)

Release `v1.0.0` accompanied an earlier, longer manuscript of the same work
("Paper VII"). Release `v1.1.0` adds everything the revised manuscript needs:
the full certification code (two-sided brackets, both forms of the remainder),
the regenerated certified tables, the analyses added in revision, and the
figure script. No data file of `v1.0.0` was changed; the only new data file is
`data/sim_probabilities.json`, plus the result files written by the new
scripts. Release `v1.2.0` adds the checks of the second revision
(`tools/paperA_R2_checks.py`, `figures/make_figures_R2.py`) and the two
provider files they read (`data/raw/`); no earlier file was changed.

Companion to [`quantum-future-feedback`](https://github.com/erankopel/quantum-future-feedback),
which carries the theory and machine-verified certificates of Papers I and II.

The entanglement-breaking index of a thermal collision feedback loop is an
integer near 90 at the certified targets of the series, and no device holds
coherence for 90 rounds. It does not have to: the round map is a fixed channel
and the composite is its power, so one round measured once determines the whole
trajectory, provided the measurement uncertainty is carried as an interval
rather than a point estimate. This repository is the hardware side of that
claim: three pre-registered campaigns on one superconducting device, 1704
seconds of quantum processor time in total.

## Layout

| Path | Contents |
|---|---|
| `src/` | Analysis core: the round unitary and ideal affine pair, the tomographic read-off, the explorer bundle (contraction, implemented index, polar rotation, anisotropy), the shared submission core and the fitted cost model |
| `hardware/` | Submission and analysis scripts for rungs 1 to 15, one pair per experiment: baseline, decoupling, delay scaling, echo, segmented idle, one- and two-qubit gate-set tomography, the virtual-Z scan and its wrong-link control, and the stability-epoch driver |
| `gates/` | **The gates.** Executable assertions that ran before any submission, at zero device cost, plus the synthetic unit tests |
| `plans/` | Pre-registered plans, the amendment record with each amendment dated against the data it had or had not seen, and the window-3 results summary |
| `data/` | One JSON per hardware job and per analysis, the stability ledger, gauge-invariant gate-set outputs and bootstraps, and the fitted cost models |
| `calibration/` | Device calibration snapshot and the QPU-second ledgers for all three windows |
| `figures/` | Figure-generation scripts for the paper |
| `tools/` | The certification and revision analyses of the Physica Scripta manuscript (`paperA_*.py`, `paperB_checks.py`, `sim_probs.py`), cost-model refits, the power and sensitivity studies, the relaxation fit and the report generator |

## Reproducing the paper's numbers

Nothing below needs a quantum processor. Every published number is re-derived
from the stored counts.

```bash
pip install numpy scipy matplotlib          # analysis only
python gates/gate_validate.py               # GATE GCORE: re-derives the paper's own
                                            # recorded numbers from stored counts and
                                            # exits non-zero if they do not reproduce
python gates/w3_gate_unittest.py            # the decision gate, 6 synthetic cases x 8 seeds
cd data                                     # the window-3 tools read and write the
export PYTHONPATH=../src                    # current folder, so run them from data/
python ../tools/w3_relaxation_fit.py        # the post-recalibration relaxation, tau = 13.8 min
python ../tools/w3_v3_forensics.py          # the eta / eta-prime decomposition, 31 per cent rotation
python ../tools/w3_report.py                # writes window3_results.txt here; it matches
                                            # plans/window3_results.txt
python ../figures/w3_figures.py             # Figs. 2 to 4, written here
```

### The Physica Scripta manuscript (release `v1.1.0`)

```bash
pip install numpy scipy matplotlib python-flint   # analysis only
python tools/paperA_tables.py      # Tables 2 to 4: two-sided certified brackets on the
                                   # stored simulated probabilities; reproduces all 51
                                   # numbers of v1.0.0 and exits non-zero otherwise (~30 s)
python tools/paperA_revision.py    # hardware brackets, the non-contractive pair of
                                   # Proposition 5, Table 5, the bias study, Table 7
                                   # (goodness of fit), Table 6 (preparation and readout
                                   # budget), Table 9 intervals (several minutes)
python tools/paperA_checks.py      # complete-positivity check and bootstrap (Section 6)
python tools/paperB_checks.py      # Tables 8 and 9 and the Supplementary Material
python figures/make_figures_R1.py  # Figures 1 and 2
python tools/sim_probs.py          # optional: regenerates data/sim_probabilities.json
                                   # (needs qiskit and qiskit-aer)
```

### Second revision (release `v1.2.0`)

```bash
pip install numpy scipy matplotlib python-flint qiskit   # qiskit only to read QPY circuits
python tools/paperA_R2_checks.py   # Tables 2, 4, 5 and Figure 2(a) with whole-number counts
                                   # and verified Clopper-Pearson limits (all entries must equal
                                   # the deposited ones), the uniform upper end of Appendix B,
                                   # timings, per-shot tests of Assumption (S), the injected-phase
                                   # simulation of Section 7.4 and the stability of the gate-set
                                   # bootstrap; writes data/paperA_R2_checks.json and exits
                                   # non-zero on any mismatch (about 4 minutes on two cores)
python figures/make_figures_R2.py  # Figures 3 and 4 of the second revision
```

`data/raw/` holds two provider files that the second-revision checks read: the
result of job `da5vbee1vhnc73fmj5i0` (the 4096-shot run, with the outcome of
every shot) and the submission record of job `da6oc9bsq5js73bj0c2g` (the first
in-loop correction job, with the executed circuits in QPY). They are as
returned by the provider, except that the user identifier in the submission
record is replaced by `REDACTED-USER`. Timings in the result file depend on the
machine.

`data/paperA_checks.json` is the output of `tools/paperA_checks.py` from which
the manuscript quotes its complete-positivity check and bootstrap. The
bootstrap draws binomial counts with numpy's generator from a fixed seed, and
numpy's binomial sampler has changed between versions, so a rerun on another
numpy version reproduces those figures within Monte Carlo error rather than
digit for digit (with numpy 2.5 the index distribution is 11: 46.7 per cent,
12: 52.9 per cent, against 47.3 and 52.3 in the record). The certified brackets
and every number in `data/paperA_tables.json` and `data/paperA_revision.json`
reproduce exactly.

`tools/paperA_cert.py` is the certification itself: verified Clopper-Pearson
limits, the 72-symbol affine propagation with the entrywise and the norm form
of the remainder, the NPT test, and the PPT test by Sylvester's criterion, all
in Arb ball arithmetic at 256 bits. The manuscript's labels map onto the names
used in this repository as follows: *statistically certified* is
*certified-given-shots*, and *estimate* is *explorer*.

`gate_validate.py` is the entry point. It is the gate the campaign itself had
to pass before any new data was trusted, and it is the fastest way for a reader
to confirm that this repository reproduces the manuscript.

Certified-given-shots quantities additionally need `python-flint>=0.9`; in
this repository they are produced by `tools/paperA_cert.py` and the scripts
that import it.
Re-submitting to hardware needs `qiskit`, `qiskit-ibm-runtime` and, for the
gate-set tomography, `pygsti>=0.10.2`; none of that is required to reproduce a
published number.

### Known issues, as of `v1.2.0`

* In `v1.0.0` the gate scripts in `gates/` could not find `src/` or `data/`
  when run as documented; `v1.1.0` adds the paths, and changes nothing else in
  them.
* `gates/w3_gate_unittest.py` currently reports case (c), "half step: optimum
  at grid edge", as failing: the gate writes the angle where the test expects it
  to refuse. The same result is obtained with the unmodified `v1.0.0` script.
  It has not been investigated for this release. The decision the gate made on
  the real data is recorded in `data/rung11b_result*.json` and does not depend
  on this test.

## The gates

The campaigns are pre-registered, and the plans in `plans/` are the record.
Gates are machine-checkable assertions that must pass on the live backend
before anything is submitted:

| Gate | Asserts |
|---|---|
| `GCORE` | the analysis pipeline re-derives the series' own published numbers from stored counts |
| `GVZ` | the inserted `rz` count equals the compiled two-qubit gate count on the targeted link, the link is non-empty, no other operation count changes, and `rz` is zero-duration on the live target |
| `GGST2` | every gate-set-tomography circuit preserves its logical gate counts through transpilation |
| `G-VZ` | the decision gate: the registered predictions and the signed-arm asymmetry against a bootstrap floor, a magnitude-tracking artefact by odd/even symmetry decomposition, and a guarded hand-off of the fitted angle |

Budget guards refuse any submission projecting past the window cap and count
jobs already in flight, since execution seconds bill asynchronously.

## Scope and honesty notes

Hardware numbers are labelled **explorer** throughout: float64, SPAM-inclusive,
single calibration epoch, no error mitigation. Certified brackets are interval
arithmetic and, from `v1.1.0`, are produced in this repository by
`tools/paperA_cert.py`.

Raw provider-format job dumps (about 24 MB) are omitted; every quantity the
paper uses is distilled into the `p0` click probabilities of
`data/rung*_result.json`. Available from the author on request.

Four amendments were made to the window-3 plan during the window. Three
preceded any submission; one, the plateau rule for the angle hand-off, was made
post hoc and is labelled as such in `plans/window3_plan_v2.txt`. Two
pre-registered predictions failed, one on the sign of a correction and one on
its mechanism, and both are recorded as failures rather than rewritten.

**No data were excluded.**

### Redaction

The cloud account and instance identifiers have been redacted from the
QPU-second ledgers and the stability ledger, replaced by stable labels
(`REDACTED-ACCOUNT-1..3`, `REDACTED-INSTANCE-1..3`). The substitution is
one-to-one, so the three separate 600-second allocations the paper describes
remain distinguishable from one another; only the identifiers are removed. No
timestamp, workload id, status or second of billed usage was altered. The
release gate refuses to tag a release if any identifier reappears.

## Citation

See `CITATION.cff`. License: MIT.
