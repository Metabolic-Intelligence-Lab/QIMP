"""Fig. 13 (v2): campaign 18 on ibm_kingston, 256 and 64 pixels with the truth-table divider.
Rows: the 16 x 16 block image on the compilation of 30 October 2026 (552 two-qubit gates), the
same circuit on the compilation of 25 September 2026 (552 gates, the pre-registered layout), the
tiled 16 x 16 image (114 gates) and the 8 x 8 block image (213 gates). Left column: the classical
quotient image. Other columns: the flat-field decode of each round, wrong pixels marked with a
red cross. Usage: .venv/bin/python scripts/generate_campaign18_images_figure.py
"""
from __future__ import annotations
import glob, json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from generate_campaign17_images_figure import decode

ROWS = [("c18_blocks_n4_lookup_kingston_recomp", "16 × 16 blocks, 30 Oct layout, 552 gates"),
        ("c18_blocks_n4_lookup_kingston", "16 × 16 blocks, 25 Sep layout, 552 gates"),
        ("c18_tiled_n4_lookup_kingston", "16 × 16 tiled, 114 gates"),
        ("c18_blocks_n3_lookup_kingston", "8 × 8 blocks, 213 gates")]


def runs_for(prefix: str) -> list[tuple[dict, dict]]:
    out = []
    for d in sorted(glob.glob(str(REPO / "data/output/ibm_hw/*/runs" / f"{prefix}_r*_hw"))):
        m = json.load(open(Path(d) / "metadata.json"))
        if not re.fullmatch(prefix + r"_r\d+", m["label"]): continue
        out.append((m, json.load(open(Path(d) / "counts.json"))))
    return sorted(out, key=lambda mc: mc[0]["round"])


def main() -> None:
    cmap = ListedColormap(["#f0f0f0", "#9ecae1", "#3182bd", "#08519c"])
    fig, axes = plt.subplots(len(ROWS), 4, figsize=(9.2, 9.2))
    pooled = {}
    for i, (prefix, title) in enumerate(ROWS):
        runs = runs_for(prefix); assert len(runs) == 3, (prefix, len(runs))
        decoded = [decode(m, c) for m, c in runs]
        R = decoded[0][0]; valid = int((R >= 0).sum()); side = R.shape[0]
        ax = axes[i, 0]
        ax.imshow(np.ma.masked_less(R, 0), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        ax.set_title(f"{title}\nclassical quotient, {valid} valid pixels", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        tot = 0
        for j, ((m, _), (_, Q)) in enumerate(zip(runs, decoded)):
            ax = axes[i, j + 1]
            ax.imshow(np.ma.masked_less(Q, 0), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            wrong = (Q != R) & (R >= 0); ys, xs = np.where(wrong)
            ax.scatter(xs, ys, marker="x", c="red", s=40 / (side / 8), lw=0.8)
            ok = valid - int(wrong.sum()); tot += ok
            ax.set_title(f"round {m['round']}: {ok}/{valid} ({100 * ok / valid:.0f} %)", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        pooled[prefix] = (tot, 3 * valid)
        print(f"{prefix:40s} pooled flat-field {tot}/{3 * valid} = {100 * tot / (3 * valid):.1f} %")
    fig.suptitle("Campaign 18, truth-table divider, ibm_kingston, TREX only, 65 536 shots; "
                 "flat-field decode of each round, red × = wrong pixel", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in range(4)]
    fig.legend(handles, [f"quotient {k}" for k in range(4)], loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = REPO / "paper/figures_autonomous/fig_campaign18_images.png"
    fig.savefig(out, dpi=300); print("wrote", out)
    assert pooled["c18_blocks_n4_lookup_kingston_recomp"] == (724, 768) and pooled["c18_blocks_n4_lookup_kingston"] == (267, 768)
    assert pooled["c18_tiled_n4_lookup_kingston"] == (768, 768) and pooled["c18_blocks_n3_lookup_kingston"] == (192, 192)
    print("pooled counts match the campaign-18 protocol record")


if __name__ == "__main__":
    main()
