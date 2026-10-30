"""Campaigns 21 to 24 (paper/HW_CAMPAIGN_21_PROTOCOL.md to _24_), one driver.

  21  Class-B ratio at q = 3, 4x4, truth-table divider, uniformly controlled load
  22  Class-A Laurdan GP on the sign-balanced 4x4 target (`gp_balanced`)
  23  the decoupling rule on a 16-bit Cuccaro adder, TREX only against TREX + XY4
  24  the parametric baseline: the pre-computed quotient image loaded and read out

Every campaign: `ibm_kingston`, best of 16 transpiler seeds fixed and SHA-256-hashed before
submission, stop rule of campaign 18, one directory per run under data/output/ibm_hw/<stamp>/runs
with counts.json, transpiled.qpy and metadata.json. `--dry-run` fixes the compilations and, for
23 and 24, checks the expected output on the noiseless simulator.

Usage: .venv/bin/python scripts/run_campaigns_21_24.py --campaign 21 [--rounds 3] [--dry-run]
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, io, json, sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit.library import UCRYGate
from qimp.processing.arithmetic import q_add
from qimp.processing.ratiometric_circuit import _ucry_plane_angles, class_b_ratio, decode_class_a_full
from qimp.runtime import ibm
from run_hardware_class_b_nonrestoring import load_dataset
import run_campaign_20 as c20

OUT = REPO / "data" / "output" / "ibm_hw"
BACKEND = "ibm_kingston"
COST = {65536: 22, 16384: 7, 4096: 3}
ADDER_A, ADDER_B, ADDER_BITS = 0xB5A3, 0x6E59, 16


def fetch_result(jid: str):
    """Poll a job with a fresh service when the session token expires (IAM tokens last an hour)."""
    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError
    for attempt in range(40):
        try:
            return ibm.get_service().job(jid).result()
        except IBMNotAuthorizedError:
            time.sleep(15)
    raise RuntimeError(f"could not fetch {jid}")


def two_q(c) -> int:
    ops = c.count_ops(); return sum(ops.get(k, 0) for k in ("cz", "cx", "ecr", "rzz"))


def parametric_circuit(R: np.ndarray, n: int, q: int) -> QuantumCircuit:
    """H on the position register, one uniformly controlled Ry per quotient bit-plane."""
    pos = list(range(2 * n)); quot = list(range(2 * n, 2 * n + q))
    qc = QuantumCircuit(2 * n + q)
    qc.h(pos)
    for bit in range(q):
        qc.append(UCRYGate(_ucry_plane_angles(R.astype(np.int64), n, bit)), [quot[bit]] + pos)
    qc.measure_all()
    return qc


def decode_parametric(counts: dict, n: int, q: int) -> np.ndarray:
    """Per-pixel quotient histograms, pixels in the convention of `_ucry_plane_angles`."""
    side = 1 << n; H = np.zeros((side * side, 1 << q))
    for key, v in counts.items():
        bits = key.replace(" ", "")[::-1]          # qubit 0 first
        p = int(bits[:2 * n][::-1], 2); val = int(bits[2 * n:2 * n + q][::-1], 2)
        H[p, val] += v
    return H / np.maximum(H.sum(axis=1, keepdims=True), 1)


def adder_circuit() -> QuantumCircuit:
    qa = QuantumCircuit(3 * ADDER_BITS + 1)
    for i in range(ADDER_BITS):
        if (ADDER_A >> i) & 1: qa.x(i)
        if (ADDER_B >> i) & 1: qa.x(ADDER_BITS + i)
    q_add(qa, list(range(ADDER_BITS)), list(range(ADDER_BITS, 2 * ADDER_BITS)), list(range(2 * ADDER_BITS, 3 * ADDER_BITS + 1)))
    qa.measure_all()
    return qa


def noiseless_string(qc: QuantumCircuit) -> str:
    from qiskit_aer import AerSimulator
    # basis-state circuit: the MPS simulator runs it as is, no transpile (49 qubits exceed the statevector target)
    res = AerSimulator(method="matrix_product_state").run(qc, shots=64).result().get_counts()
    assert len(res) == 1, res
    return next(iter(res))


def build(campaign: int) -> dict:
    C = {}
    if campaign == 21:
        for ds in ("fourvalue_q3", "random4"):
            Ia, Ib = load_dataset(ds, 2, 3); qc, _ = class_b_ratio(Ia, Ib, q=3, divider="lookup", load="ucry"); qc.measure_all()
            C[f"{ds}_n2"] = dict(circ=qc, shots=16384, meta=dict(dataset=ds, n=2, q=3, divider="lookup", load="ucry"))
    elif campaign == 22:
        Ia, Ib = load_dataset("gp_balanced", 2, 2); qc, lay = c20.build("a", Ia, Ib); qc.measure_all()
        C["a_gp_balanced_n2"] = dict(circ=qc, shots=16384, lay=lay, Ia=Ia, Ib=Ib,
                                    meta=dict(operator_class="a", dataset="gp_balanced", n=2, q=c20.Q, q_frac=c20.Q_FRAC,
                                              R_red_fp=c20.R_RED_FP, load="ucry", divider="lookup"))
    elif campaign == 23:
        qc = adder_circuit()
        C["adder16"] = dict(circ=qc, shots=4096, meta=dict(dataset="adder16", operands=[ADDER_A, ADDER_B], bits=ADDER_BITS))
    elif campaign == 24:
        for ds, n, shots in (("random4", 2, 16384), ("random4", 3, 65536), ("blocks", 4, 65536)):
            Ia, Ib = load_dataset(ds, n, 2)
            R = np.where(Ib > 0, Ia // np.maximum(Ib, 1), 3)
            C[f"{ds}_n{n}"] = dict(circ=parametric_circuit(R, n, 2), shots=shots, R=R, Ib=Ib,
                                   meta=dict(dataset=ds, n=n, q=2, divider="none", load="ucry", parametric=True,
                                             quotient_image=R.tolist(), valid=(Ib > 0).tolist()))
    return C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=int, required=True, choices=[21, 22, 23, 24])
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); N = a.campaign
    svc = ibm.get_service(); be = svc.backend(BACKEND); tgt = be.target
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    pre = OUT / stamp / f"transpiled_c{N}"; pre.mkdir(parents=True, exist_ok=True)
    C = build(N)
    for key, c in C.items():
        best = None
        for s in range(16):
            t = transpile(c["circ"], target=tgt, optimization_level=3, seed_transpiler=s)
            if best is None or two_q(t) < best[0]: best = (two_q(t), s, t)
        buf = io.BytesIO(); qpy.dump(best[2], buf); raw = buf.getvalue()
        (pre / f"{key}_{BACKEND}.qpy").write_bytes(raw)
        c.update(tcirc=best[2], two_q=best[0], seed=best[1], sha256=hashlib.sha256(raw).hexdigest(),
                 layout=sorted(best[2].layout.final_index_layout()))
        if N == 23:
            c["meta"]["expected"] = noiseless_string(c["circ"])
        if N == 24:
            from qiskit_aer import AerSimulator
            cnt = AerSimulator().run(transpile(c["circ"], AerSimulator()), shots=4096).result().get_counts()
            H = decode_parametric(cnt, c["meta"]["n"], 2); dec = H.argmax(axis=1).reshape(c["R"].shape)
            assert np.array_equal(dec, c["R"]), "parametric decode convention check failed"
        print(f"  {key:20s} {c['circ'].num_qubits} qubits, {best[0]} two-qubit gates (seed {best[1]}), sha256 {c['sha256'][:16]}"
              + (f", expected {c['meta']['expected']}" if N == 23 else ""), flush=True)
    json.dump({k: dict(two_q=c["two_q"], seed=c["seed"], sha256=c["sha256"], shots=c["shots"], layout=c["layout"],
                       **{kk: vv for kk, vv in c["meta"].items() if kk not in ("quotient_image", "valid")})
               for k, c in C.items()}, open(pre / f"manifest_{BACKEND}.json", "w"), indent=2)
    print(f"transpiled circuits written to {pre} before submission", flush=True)
    if a.dry_run:
        print("dry run: nothing submitted"); return
    Options = ibm._sampler_options_cls(); Sampler = ibm._sampler_v2_cls()
    o1 = Options(); o1.twirling.enable_measure = True
    samplers = {"trex": Sampler(mode=be, options=o1)}
    if N == 23:
        o2 = Options(); o2.twirling.enable_measure = True; o2.dynamical_decoupling.enable = True; o2.dynamical_decoupling.sequence_type = "XY4"
        samplers["trex+xy4"] = Sampler(mode=be, options=o2)
    conds = ["trex", "trex+xy4"] if N == 23 else ["trex"]
    for r in range(1, a.rounds + 1):
        for key, c in C.items():
            for cond in conds:
                remaining = svc.usage().get("usage_remaining_seconds", 0)
                tag = "" if N != 23 else ("_nodd" if cond == "trex" else "_xy4")
                label = f"c{N}_{key}{tag}_{BACKEND[4:]}_r{r}"
                if remaining < COST[c["shots"]] + 5:
                    print(f"[{label}] SKIP: {remaining} s remaining (stop rule)", flush=True); continue
                if list(OUT.glob(f"*/runs/{label}_hw/counts.json")):
                    print(f"[{label}] already on disk, not resubmitted", flush=True); continue
                t0 = time.time(); job = samplers[cond].run([c["tcirc"]], shots=c["shots"]); jid = job.job_id()
                print(f"[{label}] submitted {jid}  remaining before {remaining} s", flush=True)
                counts = dict(fetch_result(jid)[0].data.meas.get_counts())
                d = OUT / stamp / "runs" / f"{label}_hw"; d.mkdir(parents=True, exist_ok=True)
                json.dump(counts, open(d / "counts.json", "w"))
                (d / "transpiled.qpy").write_bytes((pre / f"{key}_{BACKEND}.qpy").read_bytes())
                meta = dict(label=label, campaign=N, backend=BACKEND, shots=c["shots"], mitigation=cond, job_id=jid,
                            two_q_gate_count=c["two_q"], seed_transpiler=c["seed"], transpiled_sha256=c["sha256"],
                            physical_qubits=c["layout"], round=r, remaining_before=remaining,
                            wallclock_seconds=round(time.time() - t0, 1), **c["meta"])
                extra = ""
                if N == 22:
                    total = max(len(k) for k in counts)
                    img, dzq = decode_class_a_full(counts, 2, c20.Q, c20.Q_FRAC, c["lay"], total)
                    ref, dz = c20.classical("a", c["Ia"], c["Ib"]); valid = ~dz
                    meta.update(n_valid=int(valid.sum()), match_count=int(np.sum((img == ref) & valid)),
                                sign_match=int(np.sum((np.sign(img) == np.sign(ref)) & valid)),
                                mean_abs_error=float(np.mean(np.abs(img[valid] - ref[valid]))), divzero_match=int(np.sum(dzq == dz)),
                                decoded=img.tolist(), classical=ref.tolist())
                    extra = f"  exact {meta['match_count']}/{meta['n_valid']} sign {meta['sign_match']}"
                if N == 23:
                    meta["p_correct"] = counts.get(c["meta"]["expected"], 0) / c["shots"]; extra = f"  P(correct) {meta['p_correct']:.3f}"
                if N == 24:
                    H = decode_parametric(counts, c["meta"]["n"], 2); R = c["R"]; valid = c["Ib"] > 0
                    am = H.argmax(axis=1).reshape(R.shape); ff = (H - H.mean(axis=0, keepdims=True)).argmax(axis=1).reshape(R.shape)
                    meta.update(argmax_correct=int(((am == R) & valid).sum()), flatfield_correct=int(((ff == R) & valid).sum()), n_valid=int(valid.sum()))
                    extra = f"  argmax {meta['argmax_correct']}/{meta['n_valid']} flat-field {meta['flatfield_correct']}/{meta['n_valid']}"
                json.dump(meta, open(d / "metadata.json", "w"), indent=2)
                print(f"[{label}] done  job {jid}  2q {c['two_q']}{extra}  wallclock {meta['wallclock_seconds']} s", flush=True)
    print(f"campaign {N} on {BACKEND} finished, runs under {OUT / stamp / 'runs'}", flush=True)


if __name__ == "__main__":
    main()
