#!/usr/bin/env python3
"""Regenerate the 72 simulated click probabilities of the P4 round under the
synthetic depolarising model of the paper (two-qubit strength eps, one-qubit
eps/10), exactly as hardware/register3_budget.probabilities does, and store
them so that the certified tables can be re-derived without a simulator."""
import json, sys, os
import numpy as np
import paperA_cert as C
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import qiskit, qiskit_aer

PREP = {"z+": [], "z-": ["x"], "x+": ["h"], "x-": ["x", "h"],
        "y+": ["h", "s"], "y-": ["x", "h", "s"]}
BASIS = {"x": ["h"], "y": ["sdg", "h"], "z": []}
BG = ["cx", "rz", "sx", "x"]

def build(prep, meas, f, l):
    qc = QuantumCircuit(3)
    for g in PREP[prep]:
        getattr(qc, g)(0)
    if f: qc.x(1)
    if l: qc.x(2)
    qc.unitary(Operator(C.U8), [2, 1, 0], label="round")
    for g in BASIS[meas]:
        getattr(qc, g)(0)
    return qc

def probabilities(eps):
    nm = NoiseModel()
    if eps > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(eps, 2), ["cx"])
        nm.add_all_qubit_quantum_error(depolarizing_error(eps / 10, 1), ["sx", "x"])
    sim = AerSimulator(method="density_matrix", noise_model=nm, basis_gates=BG)
    circuits = [build(*k) for k in C.KEYS]
    tq = transpile(circuits, sim, basis_gates=BG, optimization_level=3, seed_transpiler=7)
    ops = dict(tq[0].count_ops()); depth = tq[0].depth()
    for c in tq:
        c.save_probabilities_dict(qubits=[0], label="p")
    out = sim.run(tq).result()
    p0 = {}
    for i, k in enumerate(C.KEYS):
        d = out.data(i)["p"]
        p0[k] = float(sum(v for b, v in d.items() if (int(b, 0) if isinstance(b, str) else int(b)) == 0))
    return p0, ops, depth

if __name__ == "__main__":
    res = dict(qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__, levels={})
    p0, ops, depth = probabilities(0.0)
    A, c = C.pair_from_p0(p0)
    print("G0: |dA| %.2e |dc| %.2e ; compiled ops %s depth %d" % (np.linalg.norm(A - C.A_ID), np.linalg.norm(c - C.C_ID), ops, depth))
    res["G0"] = dict(dA=float(np.linalg.norm(A - C.A_ID)), dc=float(np.linalg.norm(c - C.C_ID)), ops=ops, depth=depth)
    for eps in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
        p0, ops, depth = probabilities(eps)
        A, c = C.pair_from_p0(p0)
        eta = C.fit_eta(A)
        idx = C.index_f64(A, c)
        mod = C.index_f64((1 - eta) * C.A_ID, (1 - eta) * C.C_ID)
        print("eps %.0e: eta %.6f eta/eps %.3f aniso %.3e index %s model %s" % (eps, eta, eta / eps, C.anisotropy(A), idx, mod))
        res["levels"]["%g" % eps] = dict(eta=eta, anisotropy=C.anisotropy(A), index=idx, model_index=mod,
                                        p0={str(k): v for k, v in p0.items()})
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "data") if os.path.isdir(os.path.join(here, "..", "data")) else here
    json.dump(res, open(os.path.join(out, "sim_probabilities.json"), "w"), indent=1)
