# Hardware campaign 24 — the parametric baseline on the device

Pre-registered 2026-10-30, before any job of this campaign was submitted.

## Rationale

§5.1 prices autonomy against the parametric circuit, a single NEQR load of the classically
pre-computed quotient image, in two-qubit gates. The price in read-out accuracy has not been
measured: how much of the decode error of the autonomous circuit is the arithmetic, and how much
is the load and the read-out that the parametric circuit shares with it. This campaign runs the
parametric circuit of the same targets on the same device with the same shots and decoders as
campaigns 17 and 18.

## Design

`scripts/run_campaigns_21_24.py --campaign 24`. The parametric circuit puts the position register
in uniform superposition and writes the q = 2 quotient image R (divide-by-zero pixels at the
divider's convention 2^q - 1) with one uniformly controlled Ry per bit-plane, the load of §4.1 on
one register, then measures position and quotient. No divisor register exists, so the arithmetic
identity and the joint triple do not apply; the argmax and the flat-field decoder do, over the same
valid pixels. `ibm_kingston`, TREX only, no decoupling, best of 16 transpiler seeds fixed and hashed
before submission, two rounds.

| target | pixels | shots | autonomous reference |
|---|---:|---:|---|
| `random4` 4x4 | 16 | 16 384 | campaign 17, 100 per cent (argmax and flat-field) |
| `random4` 8x8 | 64 | 65 536 | campaign 17, 84.4 per cent flat-field, 75.5 argmax |
| `blocks` 16x16 | 256 | 65 536 | campaign 18 (device run of 2026-10-30) |

6 jobs, about 100 s. Stop rule as in campaign 18.

## Bands (fixed before data)

- **B1, the load is not the limit at 64 and 256 pixels.** Parametric flat-field accuracy at least
  90 per cent on `random4` 8x8 and on `blocks` 16x16, pooled over two runs.
- **B2, the price of autonomy in accuracy.** The difference between the parametric and the
  autonomous flat-field accuracy on the same target, reported per target with its between-run
  scatter. If it is at most 15 points at 8x8 and 16x16, the arithmetic is stated to cost at most
  that much read-out accuracy at these sizes; if the parametric circuit itself falls below 90 per
  cent, the load and read-out are stated as the dominant loss and the autonomy cost is not
  separable from them.
- **B3, reported.** The 4x4 parametric result (expected 100 per cent) as the control.

## Commands

    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 24 --dry-run
    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 24 --rounds 2
    .venv/bin/python scripts/score_campaign24.py

## Deviation log

(empty)

## Execution record

2026-10-30, `ibm_kingston`, six jobs (dbi6nfdep8hs73an9nq0, dbi6nmdep8hs73an9o5g,
dbi6ntlep8hs73an9of0, dbi6og6ne4hc73be1cf0, dbi6ojohoj4c73b5l1pg, dbi6osene4hc73be1ctg), no
deviation. Parametric flat-field: `random4` 4x4 32/32, `random4` 8x8 128/128, `blocks` 16x16
511/512 (argmax 508/512). B1 pass at both sizes, B3 as expected. B2, the price of autonomy in
flat-field accuracy: 4x4 0 points; 8x8 15.6 points (100 against 84.4 pooled in campaign 17,
92.2 in the drift control of 2026-10-30), just above the 15-point threshold; 16x16 6.0 points
against the recompiled campaign-18 run (99.8 against 93.8) and 65 points against the
pre-registered 2026-09-25 compilation (34.8). The manuscript states the autonomy cost as 6-16
points at 64-256 pixels with the compilation caveat of the campaign-18 record.
