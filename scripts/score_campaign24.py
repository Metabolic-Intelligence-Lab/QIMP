"""Score campaign 24 (paper/HW_CAMPAIGN_24_PROTOCOL.md): the parametric baseline. Per target the
argmax and flat-field accuracy over valid pixels, pooled over runs, next to the autonomous result
of the same target (campaign 17 for 4x4 and 8x8, campaign 18 for 16x16) from the archived runs."""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]


def autonomous(prefix: str) -> tuple[int, int]:
    """Pooled flat-field correct / valid pixel-runs of the autonomous runs with this label prefix."""
    sys.path.insert(0, str(REPO / "scripts"))
    from score_campaign17 import score_run
    rs = [score_run(Path(d)) for d in sorted(glob.glob(str(REPO / "data/output/ibm_hw/*/runs" / f"{prefix}*_hw")))]
    return sum(r["flatfield"] for r in rs), sum(r["n_valid"] for r in rs)


def main() -> None:
    by: dict[str, list[dict]] = {}
    for d in sorted(glob.glob(str(REPO / "data/output/ibm_hw/*/runs/c24_*_hw"))):
        m = json.load(open(Path(d) / "metadata.json")); by.setdefault(f"{m['dataset']}_n{m['n']}", []).append(m)
    ref = {"random4_n2": "c17_random4_n2_lookup_kingston", "random4_n3": "c17_random4_n3_lookup_kingston", "blocks_n4": "c18_blocks_n4_lookup_kingston"}
    out = {}
    print(f"{'target':12s} {'runs':>4} {'2q':>5} {'parametric argmax':>18} {'parametric flat-field':>22} {'autonomous flat-field':>22} {'difference':>11}")
    for k, ms in by.items():
        nv = ms[0]["n_valid"]; tot = nv * len(ms)
        am = sum(m["argmax_correct"] for m in ms); ff = sum(m["flatfield_correct"] for m in ms)
        a_ff, a_tot = autonomous(ref[k]) if k in ref else (0, 0)
        pa, pf = 100 * am / tot, 100 * ff / tot; af = 100 * a_ff / a_tot if a_tot else float("nan")
        print(f"{k:12s} {len(ms):4d} {ms[0]['two_q_gate_count']:5d} {am:7d}/{tot:<4d} {pa:5.1f} % {ff:9d}/{tot:<4d} {pf:5.1f} % {a_ff:9d}/{a_tot:<4d} {af:5.1f} % {pf - af:+10.1f}")
        out[k] = dict(runs=len(ms), two_q=ms[0]["two_q_gate_count"], argmax=am, flatfield=ff, pooled=tot,
                      autonomous_flatfield=a_ff, autonomous_pooled=a_tot, jobs=[m["job_id"] for m in ms])
    json.dump(out, open(REPO / "paper/data_autonomous/campaign24_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
