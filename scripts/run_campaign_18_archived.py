"""Campaign 18 on the device (paper/HW_CAMPAIGN_18_PROTOCOL.md): execute the compilations fixed
and fingerprinted on 2026-09-25 unchanged (same layout, same routing), as campaign 16 did for its
re-executions. Each QPY is checked against the manifest's SHA-256 before submission. TREX only, no
decoupling, 65 536 shots, three rounds, each round every target once, stop rule of the protocol.

Usage: .venv/bin/python scripts/run_campaign_18_archived.py [--rounds 3] [--dry-run]
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from qiskit import qpy
from qimp.runtime import ibm
from run_campaign_18 import COST, OUT

PRE = OUT / "20260925T153234Z" / "transpiled_c18"
BACKEND = "ibm_kingston"
ORDER = ["blocks_n4", "tiled_n4", "blocks_n3"]


def fetch_result(jid: str):
    """Poll a job with a fresh service when the session token expires (IAM tokens last an hour)."""
    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError
    for attempt in range(40):
        try:
            return ibm.get_service().job(jid).result()
        except IBMNotAuthorizedError:
            time.sleep(15)
    raise RuntimeError(f"could not fetch {jid}")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--start-round", type=int, default=1); ap.add_argument("--pre", default=str(PRE)); ap.add_argument("--targets", nargs="*", default=ORDER); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    pre = Path(a.pre)
    man = json.load(open(pre / f"manifest_{BACKEND}.json"))
    circuits = {}
    for key in a.targets:
        raw = (pre / f"{key}_{BACKEND}.qpy").read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == man[key]["sha256"], (key, sha, man[key]["sha256"])
        circ = qpy.load(open(pre / f"{key}_{BACKEND}.qpy", "rb"))[0]
        n2 = sum(v for k, v in circ.count_ops().items() if k in ("cz", "cx", "ecr", "rzz"))
        assert n2 == man[key]["two_q"], (key, n2, man[key]["two_q"])
        circuits[key] = dict(man[key], circ=circ)
        print(f"  {key:10s} fingerprint OK  sha256 {sha[:16]}  2q {n2}  layout {man[key]['layout']}", flush=True)
    if a.dry_run:
        print("dry run: fingerprints verified, nothing submitted"); return
    svc = ibm.get_service(); be = svc.backend(BACKEND)
    Options = ibm._sampler_options_cls(); opts = Options(); opts.twirling.enable_measure = True
    Sampler = ibm._sampler_v2_cls(); sampler = Sampler(mode=be, options=opts)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    for r in range(a.start_round, a.rounds + 1):
        for key in a.targets:
            c = circuits[key]
            remaining = svc.usage().get("usage_remaining_seconds", 0)
            label = f"c18_{key}_lookup_{BACKEND[4:]}{a.tag}_r{r}"
            if remaining < COST[c["shots"]] + 5:
                print(f"[{label}] SKIP: {remaining} s remaining (stop rule)", flush=True); continue
            if list(OUT.glob(f"*/runs/{label}_hw/counts.json")):
                print(f"[{label}] already on disk, not resubmitted", flush=True); continue
            t0 = time.time(); job = sampler.run([c["circ"]], shots=c["shots"]); jid = job.job_id()
            print(f"[{label}] submitted {jid}  remaining before {remaining} s", flush=True)
            res = fetch_result(jid)
            counts = dict(res[0].data.meas.get_counts())
            d = OUT / stamp / "runs" / f"{label}_hw"; d.mkdir(parents=True, exist_ok=True)
            json.dump(counts, open(d / "counts.json", "w"))
            (d / "transpiled.qpy").write_bytes((pre / f"{key}_{BACKEND}.qpy").read_bytes())
            meta = dict(label=label, campaign=18, dataset=c["ds"], n=c["n"], q=2, divider="lookup", load="ucry", backend=BACKEND,
                        shots=c["shots"], mitigation="trex", job_id=jid, two_q_gate_count=c["two_q"], seed_transpiler=c["seed"],
                        transpiled_sha256=c["sha256"], physical_qubits=c["layout"], round=r, remaining_before=remaining,
                        wallclock_seconds=round(time.time() - t0, 1), compiled_on=("2026-09-25" if "20260925" in str(pre) else "2026-10-30"), source=str(pre.resolve().relative_to(REPO)))
            json.dump(meta, open(d / "metadata.json", "w"), indent=2)
            print(f"[{label}] done  job {jid}  2q {c['two_q']}  wallclock {meta['wallclock_seconds']} s", flush=True)
    print(f"campaign 18 on {BACKEND} finished, runs under {OUT / stamp / 'runs'}", flush=True)


if __name__ == "__main__":
    main()
