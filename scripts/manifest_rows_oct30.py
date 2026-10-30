"""Append the 30 October 2026 campaigns (18 on the device, the drift control, 21 to 24) to
paper/data_autonomous/campaign3_manifest.md, one row per configuration, from the archived
metadata. Idempotent: rows already present are not duplicated."""
from __future__ import annotations
import glob, json, re
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
MAN = REPO / "paper/data_autonomous/campaign3_manifest.md"

def main() -> None:
    rows: dict[str, list[dict]] = {}
    for d in sorted(glob.glob(str(REPO / "data/output/ibm_hw/2026103*/runs/*_hw"))):
        m = json.load(open(Path(d) / "metadata.json")); m["_dir"] = d
        key = re.sub(r"_r\d+$", "", m["label"]); rows.setdefault(key, []).append(m)
    text = MAN.read_text(); out = []
    for key, ms in rows.items():
        if f"`{key}`" in text: continue
        m = ms[0]; ds = m.get("dataset", "adder16")
        n = m.get("n"); q = m.get("q", m.get("bits"))
        cls = ""
        if key.startswith("c22"): cls = ", Class A"
        if key.startswith("c23"): ds = "16-bit Cuccaro adder"
        if key.startswith("c24"): cls = ", parametric load"
        dsq = f"{ds} (" + (f"$n{{=}}{n}$, " if n is not None else "") + f"$q{{=}}{q}$)" + cls if key.startswith("c23") is False else f"{ds} (q{{=}}16)"
        div = {"lookup": "lookup", "nonrestoring": "nonrestoring"}.get(m.get("divider"), m.get("divider") or ("lookup map" if key.startswith("c22") else "none"))
        load = m.get("load", "ucry")
        mit = {"trex": "TREX", "trex+xy4": "TREX + XY4"}.get(m.get("mitigation", "trex"), m.get("mitigation"))
        cx = sorted(set(int(x["two_q_gate_count"]) for x in ms)); cxs = f"{cx[0]}" if len(cx) == 1 else f"{cx[0]}–{cx[-1]}"
        jobs = ", ".join(x["job_id"] for x in ms)
        out.append(f"| `{key}` | {dsq} | {div} | {load} | {m['backend']} | {mit} | {m['shots']} | {cxs} | {len(ms)} | 2026-10-30 | {jobs} |")
    if out:
        MAN.write_text(text.rstrip("\n") + "\n" + "\n".join(out) + "\n"); print(f"appended {len(out)} rows")
    else: print("nothing to append")

if __name__ == "__main__":
    main()
