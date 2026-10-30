"""Score campaign 23 (paper/HW_CAMPAIGN_23_PROTOCOL.md): the 16-bit adder with and without
decoupling. Per run: P(correct), mean per-bit accuracy over the 17 output bits, margin of the
modal string over the runner-up; paired comparison round by round; the per-bit profile (B3)."""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]


def score(d: Path) -> dict:
    m = json.load(open(d / "metadata.json")); c = json.load(open(d / "counts.json"))
    exp = m["expected"]; shots = sum(c.values()); bits = m["bits"]
    # measure_all: the string lists qubit (N-1) ... 0; the output is b (qubits 16..31) and the carry-out (qubit 48)
    nq = len(exp); out_idx = list(range(bits, 2 * bits)) + [3 * bits]
    def outbits(s): s = s[::-1]; return "".join(s[i] for i in out_idx)
    e = outbits(exp); acc = np.zeros(len(e))
    hist: dict[str, int] = {}
    for k, v in c.items():
        o = outbits(k); hist[o] = hist.get(o, 0) + v
        acc += v * np.array([1.0 if o[i] == e[i] else 0.0 for i in range(len(e))])
    top = sorted(hist.values(), reverse=True)
    return dict(label=m["label"], cond=m["mitigation"], round=m["round"], two_q=m["two_q_gate_count"],
                p_correct=hist.get(e, 0) / shots, per_bit=(acc / shots).tolist(), mean_bit=float(acc.mean() / shots),
                margin=(top[0] - (top[1] if len(top) > 1 else 0)) / shots, job=m["job_id"])


def main() -> None:
    runs = [score(Path(d)) for d in sorted(glob.glob(str(REPO / "data/output/ibm_hw/*/runs/c23_*_hw")))]
    by = {}
    for r in runs: by.setdefault(r["cond"], {})[r["round"]] = r
    print(f"{'condition':10s} {'round':>5} {'P(correct)':>11} {'mean bit acc':>13} {'margin':>8}")
    for cond, rs in by.items():
        for k, r in sorted(rs.items()): print(f"{cond:10s} {k:5d} {r['p_correct']:11.3f} {r['mean_bit']:13.3f} {r['margin']:8.3f}")
    pairs = [(by["trex"][k], by["trex+xy4"][k]) for k in by.get("trex", {}) if k in by.get("trex+xy4", {})]
    wins = sum(1 for a, b in pairs if a["p_correct"] > b["p_correct"])
    mb = lambda cond: float(np.mean([r["mean_bit"] for r in by[cond].values()])) if cond in by else float("nan")
    print(f"\npairs where no-DD beats XY4 on P(correct): {wins}/{len(pairs)}; mean per-bit accuracy no-DD {mb('trex'):.3f} vs XY4 {mb('trex+xy4'):.3f} (difference {mb('trex') - mb('trex+xy4'):+.3f})")
    print("B1 (rule holds): ", "PASS" if wins >= 3 and mb("trex") - mb("trex+xy4") >= 0.02 else "no")
    for cond in by:
        prof = np.mean([r["per_bit"] for r in by[cond].values()], axis=0)
        print(f"per-bit accuracy {cond:9s}: " + " ".join(f"{x:.2f}" for x in prof))
    json.dump(dict(runs=runs, pairs_won=wins, n_pairs=len(pairs)), open(REPO / "paper/data_autonomous/campaign23_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
