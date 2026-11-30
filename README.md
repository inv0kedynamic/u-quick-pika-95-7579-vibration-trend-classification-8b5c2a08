# Vibration Trend Classification and Onset Estimation

Entry for the make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3, standard library only, deterministic) reads each
`.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) — one JSON object
`{"timestamps": [...], "values": [...]}` holding an irregularly sampled
vibration series — and writes the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`): one JSON line with exactly
the keys `label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For a change, `onset_time` estimates when the
transition began; otherwise it is `null`.

## Method

All analysis is done on log-values, so multiplicative level shifts are
additive and thresholds are ratios.

1. **Floor split.** Readings logged while the sensor is inactive form a
   low group separated from the active readings by a wide
   multiplicative gap in the sorted values; if no such gap exists, a
   two-means split of the log-values is accepted as the floor only when
   the low cluster is tight, well separated, and interleaved over the
   whole time range (a genuine early baseline is a contiguous block and
   is never removed).
2. **Insufficient-data rules A and B** are applied exactly as specified:
   fewer than 15 active readings, or an active span under 14 days.
3. **Glitch cleaning.** A reading far from both neighbours (which agree
   with each other) is dropped for shape analysis only; it still counts
   toward the rules and the confirmation spans.
4. **Segmentation.** Cleaned readings are grouped into count-bins
   (~6 readings, median log-value) and split by recursive binary
   segmentation (a split must clear both an absolute shift floor and a
   4-sigma significance bar on the segment means).
5. **Classification around the largest upward jump.** What the level
   does after the jump separates the change labels: it keeps rising
   (sustained rise), returns at least halfway to the level it departed
   from (spike), or holds a new high no earlier segment reached (step;
   a return to an earlier high regime is not a step). Excursions that
   start right after a long inactive gap and peak on their first
   reading are restart transients, not spikes.
6. **Fallbacks.** A spread monotone climb (several substantial upward
   jumps, no downward jump, final level reached only near the end) is
   classified as a sustained rise even when no single jump dominates.
   A spike too short to form a bin majority is found by bin-level and
   reading-level excursion scans; a second similar excursion marks
   recurring operating levels and vetoes the spike.
7. **Confirmation.** A change is reported only when it meets the
   brief's counts and spans (>= 6 active readings spanning >= 10 days
   strictly before the onset, >= 7 spanning >= 14 days at/after it).
   A short, clear upward tail that cannot confirm is tested against
   rule C and reported as `insufficient_data` when it matches.
8. **Onset estimation.** Around a detected transition, readings are
   split by the two levels and the estimate walks back over the ramp —
   only through readings in the middle band of the transition,
   referenced to the local pre-transition level — to where the climb
   began. Rise onsets are cross-checked by back-extrapolating a
   log-linear fit of the climb's early part to the local level it
   departed from. Across a long inactive gap the bracketing midpoint
   is reported.

## Validation

- Kit dev examples (8 cases, scored with the kit's own checker):
  **8/8 pass**.
- A synthetic suite of 23 generated series with known ground truth —
  linear / accelerating / two-stage / slowing rises, abrupt / small /
  gap / ramp / overshoot steps, full and partial spikes, spikes on a
  floor-mixture series, cycles, glitches, restart transients,
  recurring levels, regime returns, and rules A/B/C — passes **22/23**
  (the miss is an accelerating rise whose onset is off by ~3 days past
  tolerance; its label is correct).
- Deterministic: repeated runs produce byte-identical output.
- A worst-case 30,000-reading series completes in ~0.7 s, inside the
  1.2 s per-case cap.

## Running

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
# or: python3 main.py path/to/case.in
```
