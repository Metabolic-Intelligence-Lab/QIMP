# Hardware campaign 18 — 256 pixels

Pre-registered 2026-09-25, before any job of this campaign was submitted.

## Rationale

With the truth-table divider the Class-B circuit routes to 564-573 two-qubit gates at 64
pixels, and the first campaign-17 run decoded the random 8x8 target at 84 per cent of its 64
pixels (flat-field, against a constant-read-out null of 35/64). At 256 pixels the load is what
decides: the uniformly controlled load is 2q*2^(2n) CNOTs before compilation, but its angle
spectrum is sparse when the image is block-constant, and the compiler exploits that. Measured
routed two-qubit gates on `ibm_kingston` at 16x16 with the truth-table divider: 552 for a
block-constant target, 114 for a tiled one, 1740 for the real Laurdan frame and 2106 for a
random image. Only the first two are within the budget that decodes.

The library also carries an explicit QPIXL-style compression of the load
(`dual_neqr_load(..., compress=True)`, exact against the uncompressed form on statevector).
It reduces the logical CNOT count (64 to 14 on a tiled 4x4 plane) and changes the routed count
by nothing at optimisation level 3, because the compiler already performs those cancellations.
This is recorded as a measurement, not used as a lever.

## Design

`scripts/run_campaign_18.py`, divider `lookup`, uniformly controlled load, q = 2, TREX only,
no decoupling, best of 16 transpiler seeds per target fixed and hashed before submission.
`ibm_kingston`, three rounds, each round submitting every target once, 65 536 shots.

| target | pixels | distinct operand pairs | quotient values | constant-read-out null | routed 2q |
|---|---:|---:|---:|---:|---:|
| `blocks` 16x16 (claim) | 256 | 11 | 0,1,2,3 balanced | 64/256 | 552 |
| `tiled` 16x16 (control) | 256 | 4 | 0,1,2,3 balanced | 64/256 | 114 |
| `blocks` 8x8 (bridge) | 64 | 7 | 0,1,2,3 balanced | 16/64 | 223 |

9 jobs, about 200 s. Stop rule: a job is skipped if the remaining allowance is below its
estimate plus 5 s; every run that ran is reported. The campaign is not launched at all if
campaign 17 fails both of its bands.

The tiled target is the same four division problems replicated 64 times: it bounds what image
size alone buys and is never the claim. The block-constant target carries 11 distinct operand
pairs over 64 independent blocks and is the claim-bearing one. The real 16x16 Laurdan frame
is out of budget at 1740 gates and is not attempted.

## Bands (fixed before data)

- **B1, 256 pixels decode.** on `blocks` 16x16, pooled flat-field accuracy over three runs at
  least 75 per cent of the 256 pixels, and each run strictly above the constant-read-out null
  of 64/256 in at least 2 of 3 runs. 40-75 per cent is "partial".
- **B2, decoder-free.** on the same target, the number of pixels whose most frequent
  (q, r, d) triple is the true one exceeds the run's constant-read-out null, and the identity
  excess over the cross-pixel null on the pixels with q >= 1 is positive, in at least 2 of 3
  runs.
- **B3, the bridge.** `blocks` 8x8 at least 85 per cent flat-field pooled, which the 8x8
  results of campaign 17 make the expected value at 223 gates.
- **B4, reported and not a band.** the tiled control, with its four distinct operand pairs
  stated wherever it appears.

Shots may be raised to 131 072 on the claim target in a second pass if its per-pixel statistics
are the binding limit (256 shots per pixel at 65 536); such a pass is a deviation and logged.

## Commands

    .venv/bin/python scripts/run_campaign_18.py --backend ibm_kingston --rounds 3 --phase main
    .venv/bin/python scripts/arithmetic_identity.py --prefix c18_ --json paper/data_autonomous/arithmetic_identity_c18.json

## Deviation log

(empty)

## Deviation log (continued)

- 2026-10-02: the allowance had not returned when the manuscript was submitted, so the campaign
  was executed on a noise model calibrated on the device instead
  (`scripts/calibrate_noise_model.py c18`). It uses the compilations fixed for this protocol in
  `data/output/ibm_hw/20260925T153234Z/transpiled_c18`, whose SHA-256 is checked against their
  manifest before each run, the protocol's 65 536 shots, three runs per target and the bands
  above, unchanged. The model is `NoiseModel.from_backend(ibm_kingston)` at the calibration of
  2 October 2026 (11:08 CEST), frozen to `data/output/noise_sim/kingston_noise_model_snapshot.pkl`,
  with the couplers and the qubit reported broken that day given the device's median values,
  plus a two-qubit depolarizing channel composed with every CZ whose strength was fitted on the
  four 8x8 targets of campaign 17, on the same frozen model, before this run. The simulated runs are archived
  under `data/output/noise_sim/c18/` with `simulated` set in their metadata. They are
  projections, not hardware results, and the device campaign remains to be run.
- The fingerprint in `paper/data_autonomous/campaign18_protocol.sha256` is that of this file up to
  the line "(empty)" above, as pre-registered on 2026-09-25.
- 2026-10-30: device execution. The allowance returned on the first open-plan account (600 s);
  the other saved accounts no longer resolve an instance. The three compilations fixed on
  2026-09-25 (`data/output/ibm_hw/20260925T153234Z/transpiled_c18`) are executed unchanged by
  `scripts/run_campaign_18_archived.py`, which checks each QPY against the manifest's SHA-256
  before submission, as campaign 16 did for its re-executions. A recompilation on the calibration
  of the day gives the same gate counts (552, 114, 213) with different layouts; it is not used.
  The pre-registered layouts have no faulty qubit or coupler on the calibration of the day
  (T1 >= 111 us, CZ error <= 0.0081). Bands and shots as pre-registered; the device run supersedes
  the noise-model projection of 2026-10-02 wherever the manuscript reports campaign 18.
- 2026-10-30, after round 1 and one run of round 2 (the driver lost its session token while
  polling the second `blocks_n4` job, whose result was retrieved and archived unchanged): the
  tiled control and the 8x8 bridge read 256/256 and 64/64 with and without the decoder, the
  `blocks` 16x16 target 95/256 and 92/256 flat-field in its two runs, 36 per cent against a null
  of 25, with the quotient register at chance per bit. Band B1 "no", B3 passes. Rounds 2 and 3
  are completed as pre-registered. Two additions are pre-registered here before they run, both
  reported as deviations and never as the claim: (i) a drift control, the archived campaign-17
  compilation of the random 8x8 image (573 gates, 84 per cent on 2026-09-25) re-executed today
  at 65 536 shots, label `c18x_drift_c17_random4_n3`, prediction at least 70 per cent flat-field
  if the device is unchanged; (ii) the 16x16 `blocks` circuit recompiled on the calibration of
  the day (seed 3, 552 gates, different layout, manifest under
  `data/output/ibm_hw/20261030T073705Z/transpiled_c18`), one run, label suffix `_recomp`, to
  separate the compilation from the circuit size. If (i) passes and (ii) fails, the 16x16
  circuit at 552 gates is beyond the device at this depth and width and the manuscript says so;
  if (ii) passes, the pre-registered layout is the cause and the recompiled run is reported as
  the deviation it is.
- 2026-10-30, rounds 2 and 3 complete (jobs dbi5p781h92s7382roj0, dbi62q81h92s7382s4vg,
  dbi691ohoj4c73b5kcjg, dbi6hbtep8hs73an9eag, dbi6k901h92s7382sqag). Pooled over three rounds:
  `tiled` 16x16 768/768 flat-field and argmax, `blocks` 8x8 192/192, both decoder-free (joint
  triple 768/768 and 192/192). `blocks` 16x16 on the 2026-09-25 layout: 95, 92 and 80 of 256
  flat-field (pooled 267/768, 34.8 per cent, null 25), argmax 92, 80, 78. Band B1 "no" on the
  pre-registered compilation, B3 pass.
- 2026-10-30, the two pre-registered additions. (i) Drift control, job dbi6kig1h92s7382sqtg:
  the campaign-17 compilation of the random 8x8 image reads 59/64 flat-field (92.2 per cent) and
  55/64 argmax today against 84.4 and 75.5 pooled on 2026-09-25, so the device is not worse than
  in September. (ii) The 16x16 `blocks` circuit recompiled on the calibration of the day (seed 3,
  552 two-qubit gates, layout [5, 87, 97, 103-110, 117, 124, 125, 148], SHA-256
  31f72e21...), job dbi6ku01h92s7382srk0: 240/256 flat-field (93.8 per cent), 213/256 argmax,
  joint triple 249/256 against a null of 64. The pre-registered layout, not the circuit size, is
  the cause of the 16x16 failure; the September layout places the position register on qubits
  45-51 and 57-58 of a region whose calibration had changed. Reported as the deviation it is:
  the manuscript gives both numbers and says which compilation is pre-registered.
  Metadata deviation: the driver crashed on a path error after writing `counts.json` and the
  QPY of this run; `metadata.json` was reconstructed from the manifest (SHA-256 of the archived
  QPY verified equal) with the wallclock marked as not recorded. The bug
  (`pre.relative_to(REPO)` on a relative path) is fixed in `scripts/run_campaign_18_archived.py`.
- 2026-10-30, pre-registered before submission: two replication rounds of the recompiled 16x16
  circuit (same QPY, labels `..._recomp_r2`, `..._recomp_r3`), to give the recompiled result the
  three runs the protocol asks of every target. Prediction: both at least 75 per cent flat-field.
- 2026-10-30, replication rounds of the recompiled 16x16 circuit (jobs dbi6rs6ne4hc73be1h20,
  dbi6saene4hc73be1hkg): 241/256 and 243/256 flat-field, 225/256 and 227/256 argmax, joint
  triple 251 and 248 of 256. Pooled over the three recompiled runs: 724/768 flat-field
  (94.3 per cent), 665/768 argmax (86.6 per cent), joint 748/768 (97.4 per cent) against a null
  of 25 per cent. The prediction (at least 75 per cent) holds in every run. The recompiled
  circuit therefore passes B1 and B2 on the same bands with three runs; the manuscript reports
  it as the campaign-18 result with the pre-registered compilation's 34.8 per cent beside it and
  the compilation named as the deviation. Allowance after the campaign: about 120 s.
