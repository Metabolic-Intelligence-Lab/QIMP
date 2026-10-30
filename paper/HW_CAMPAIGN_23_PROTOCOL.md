# Hardware campaign 23 — the decoupling rule on a circuit that is not ours

Pre-registered 2026-10-30, before any job of this campaign was submitted.

## Rationale

§6.3 measures the dynamical-decoupling penalty on the Class-B ratio circuit and its mechanism,
relaxation while the pulses hold qubits inverted, and states a rule for circuits that compute and
measure in the computational basis: omit decoupling. The rule is stated from one circuit family
on two devices. This campaign tests it on a textbook circuit with no divider and no image: a
16-bit Cuccaro ripple-carry adder (`q_add`, the primitive of §3.2) on two fixed basis-state
operands, measured in the computational basis, where the correct output is a single bit string
known in advance.

## Design

`scripts/run_campaigns_21_24.py --campaign 23`, `q_add` at q = 16 on operands a = 0xB5A3 and
b = 0x6E59 (sum 0x123FC, carry-out 1), 16 + 16 + 17 = 49 qubits, `ibm_kingston`, best of 16
transpiler seeds fixed and hashed before submission (routed two-qubit gates recorded in the
manifest), 4096 shots. Two conditions, submitted alternately, four runs each: TREX only, and
TREX with the runtime's XY4 decoupling (the default stack of §6.3). 8 jobs, about 25 s. Stop rule
as in campaign 18.

Observables per run, computed by `scripts/score_campaign23.py` from the archived counts: the
probability of the exact correct 17-bit output string P(correct), the mean per-bit accuracy over
the 17 output bits, and the margin of the modal string over the runner-up.

## Bands (fixed before data)

- **B1, the rule holds.** P(correct) is higher without decoupling than with it in at least 3 of
  the 4 alternating pairs, and the mean per-bit accuracy without decoupling exceeds that with
  decoupling by at least 0.02 pooled over the four runs. Then the rule of §6.3 is stated for
  computational-basis circuits in general, with this adder as the second instance.
- **B2, the rule does not transfer.** Decoupling helps or the difference is within the between-run
  scatter: the rule is restricted to the ratio circuit and §6.3 says so.
- **B3, reported.** The per-bit profile along the carry chain (which bits are lost first) in both
  conditions, as a description.

## Commands

    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 23 --dry-run
    .venv/bin/python scripts/run_campaigns_21_24.py --campaign 23 --rounds 4
    .venv/bin/python scripts/score_campaign23.py

## Deviation log

(empty)

## Execution record

2026-10-30, `ibm_kingston`, eight jobs alternating TREX / TREX+XY4 (dbi6p5lep8hs73an9q00,
dbi6pao1h92s7382t2l0, dbi6pd8hoj4c73b5l2rg, dbi6pm81h92s7382t350, dbi6pp81h92s7382t3a0,
dbi6q3ohoj4c73b5l3m0, dbi6q8tep8hs73an9rd0, dbi6qf01h92s7382t480), 344 routed two-qubit gates
on 49 qubits, no deviation. P(correct) of the 17-bit output: 0.009, 0.006, 0.005, 0.020 without
decoupling and 0.014, 0.015, 0.020, 0.015 with it (the driver's inline figure counts the full
49-bit string and is lower). Mean per-bit accuracy 0.727, 0.735, 0.720, 0.756 without and
0.668, 0.669, 0.691, 0.685 with, pooled 0.735 against 0.678 (+0.056), the two sets disjoint.
Band B1 fails on its first clause (no-DD wins P(correct) in 1 of 4 pairs) and passes on its
second; the outcome is B2 as pre-registered, with the qualification that P(correct) sits at a
1-2 per cent floor in both conditions and does not discriminate, while the per-bit accuracy
favours no decoupling in every round. B3: without decoupling output bit 1 reads 0.23 (below
chance, one qubit) and the other sixteen bits 0.61-0.95; with decoupling the profile is flatter,
0.58-0.86, with the loss concentrated on the middle bits of the carry chain (bits 7-10).
