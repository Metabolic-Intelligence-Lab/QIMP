# Hardware campaign 22 — Laurdan GP on a sign-balanced target

Pre-registered 2026-10-30, before any job of this campaign was submitted.

## Rationale

In campaign 20 the Class-A map (`class_a_gp_lookup`, q = q_frac = 2) returned every pixel of the
four-value 2x2 target in one run and sat at its constant-read-out null on the Laurdan 4x4 and 8x8
patches, where every informative pixel has negative GP and the sign qubit is pulled toward the
relaxed state (§6.8). The noise model calibrated on campaign 17 (§6.9) projects 100 per cent of
the values exact on a 4x4 target balanced over the four GP values -1, -1/4, +1/4 and +1 at 463
routed two-qubit gates, and 17 per cent at 8x8. This campaign runs the 4x4 projection on the
device. The 8x8 target is below its null in projection and is not attempted.

## Design

`scripts/run_campaigns_21_24.py --campaign 22`, `class_a_gp_lookup` with the uniformly controlled
load, q = q_frac = 2, dataset `gp_balanced` at n = 2 (16 pixels, four GP values with four pixels
each, two of each sign, no divide-by-zero pixel, constant-read-out null 4/16), TREX only, no
decoupling, `ibm_kingston`, best of 16 transpiler seeds fixed and hashed before submission, three
runs, 16 384 shots. 3 jobs, about 21 s. Stop rule as in campaign 18. Decoders: the pre-registered
decoder of campaign 20, the per-pixel majority over the decoded observable, and the sign read from
its own qubit as a secondary read-out.

## Bands (fixed before data)

- **B1, the GP decodes on a balanced target.** Pooled exact-value accuracy over three runs at
  least 75 per cent of 16 pixels, each run strictly above the constant null of 4/16. 40-75 per
  cent is "partial".
- **B2, the sign.** The sign by majority vote correct in at least 14 of 16 pixels pooled over the
  runs, both signs represented among the correct ones.
- **B3, the mechanism check.** If B1 passes, the campaign-20 failure on the one-signed Laurdan
  patch is attributed to the relaxation pull of §6.8 as the likely cause; if B1 fails with the
  sign qubit correct from its own read-out in fewer than half of the informative pixel-runs, the
  pull acts on balanced targets too and §6.8 is rewritten accordingly.

## Commands

    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 22 --dry-run
    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 22 --rounds 3
    .venv/bin/python scripts/score_campaign20.py --prefix c22_

## Deviation log

(empty)

## Execution record

2026-10-30, `ibm_kingston`, three jobs (dbi6leghoj4c73b5kt6g, dbi6li0hoj4c73b5ktd0,
dbi6llg1h92s7382stb0), 447 two-qubit gates, no deviation. Exact GP value 16/16 in every run
(pooled 48/48, null 4/16), sign by majority 48/48 with both signs represented, MAE 0. Bands B1
and B2 pass; B3: the campaign-20 failure on the one-signed Laurdan patch is attributed to the
relaxation pull of §6.8, since the same circuit family decodes a balanced target exactly.
