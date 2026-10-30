# Hardware campaign 21 — 3-bit intensities at 16 pixels with the truth-table divider

Pre-registered 2026-10-30, before any job of this campaign was submitted.

## Rationale

Every hardware decode of the manuscript is at q = 2, two bits of intensity. The one q = 3 run
(campaign 6, long-division divider, about 1300 routed two-qubit gates, 2x2) read 9 of 16
pixel-runs with the flat-field decoder and nothing with the argmax. The truth-table divider costs
277 CNOTs at q = 3 against 305 for the long-division one (Table 5), with no carry registers, and
the uniformly controlled load adds one bit-plane per channel. On `ibm_kingston` the Class-B circuit
at q = 3 and 4x4 routes to about 700 two-qubit gates on a tiled four-value target and about 870 on
a random image (best of 6 seeds at design time; the fixed compilations below use 16 seeds), the
range at which the q = 2 circuit decoded 16 pixels at 84 to 98 per cent with the long-division
divider (Table 14). 8x8 at q = 3 routes to about 1470 gates and is not attempted.

## Design

`scripts/run_campaigns_21_24.py --campaign 21`, divider `lookup`, uniformly controlled load,
q = 3, TREX only, no decoupling, `ibm_kingston`, best of 16 transpiler seeds per target fixed and
hashed before submission, three rounds, each round every target once, 16 384 shots (1024 per
pixel).

| target | pixels | quotient values | constant-read-out null | chance per pixel |
|---|---:|---|---:|---:|
| `fourvalue_q3` tiled 4x4 (claim) | 16 | 0, 3, 5, 7, four pixels each | 4/16 | 1/8 |
| `random4` at q = 3 (probe) | 16 | 0, 1, 2, 6, 7 | 7/16 | 1/8 |

6 jobs, about 45 s. Stop rule: a job is skipped if the remaining allowance is below its estimate
plus 5 s. Decoders: argmax and flat-field (decoder A of §6.4), the arithmetic identity and the
joint (q, a, d) triple of `scripts/arithmetic_identity.py` as in campaign 17.

## Bands (fixed before data)

- **B1, 3-bit quotients decode at 16 pixels.** On the tiled target, pooled flat-field accuracy
  over three runs at least 75 per cent of 16 pixels, and each run strictly above the constant
  null of 4/16. 40-75 per cent is "partial"; below is "no".
- **B2, decoder-free.** On the tiled target, the true (q, a, d) triple is the most frequent one in
  more pixels than the constant null of the best single triple, with a positive identity excess
  over the cross-pixel null on the pixels with q >= 1, in at least 2 of 3 runs.
- **B3, the random image.** Flat-field pooled accuracy strictly above its constant null of 7/16
  in at least 2 of 3 runs; reported with the value-imbalance caveat of §6.5 whatever it reads.

## Commands

    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 21 --dry-run
    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 21 --rounds 3
    .venv/bin/python scripts/score_campaign17.py --prefix c21_
    .venv/bin/python scripts/arithmetic_identity.py --prefix c21_ --json paper/data_autonomous/arithmetic_identity_c21.json

## Deviation log

(empty)

## Execution record

2026-10-30, `ibm_kingston`, six jobs (dbi6lsghoj4c73b5ktv0, dbi6m3mne4hc73be1980,
dbi6m76ne4hc73be19cg, dbi6mjghoj4c73b5kutg, dbi6mmune4hc73be1a10, dbi6n55ep8hs73an9nag), no
deviation. `fourvalue_q3` (691 two-qubit gates): flat-field 11, 10, 11 of 16 (pooled 32/48,
66.7 per cent, null 4/16), argmax 4, 3, 2 of 16; joint triple 11, 9, 11 of 16 against a null of
4, identity excess over the cross-pixel null positive on the q >= 1 pixels in all three runs.
`random4` (861 gates): flat-field 15, 12, 12 of 16 (pooled 39/48, 81.2 per cent, null 7/16),
argmax 9, 10, 8. Bands: B1 "partial" (66.7 per cent, every run above the null), B2 pass, B3
pass. The flat-field decoder carries the 3-bit quotient where the per-pixel argmax does not.
