# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ASEP9929/makefun-vibration-trend-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ASEP9929/makefun-vibration-trend-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty "Vibration Trend Classification and Onset Estimation"](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) ($20).

## What it does

`main.py` (Python 3.13, standard library only) reads one UTF-8 JSON line
per case from `MAKEFUN_INPUT_DIR` (`{"timestamps": [...], "values": [...]}`,
irregularly sampled vibration amplitudes in elapsed days) and writes one
UTF-8 JSON line per case to `MAKEFUN_OUTPUT_DIR` with the same stem:
`{"label": ..., "onset_time": ...}`.

It classifies the series as `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and estimates the
onset time of any change.

## Method (log space: amplitudes are multiplicative)

1. Drop isolated single-point glitches (a reading is only a glitch when
   its value does not recur elsewhere in the series, so alternating
   operating levels survive).
2. Split off inactive floor readings: the largest gap between sorted
   log-values separates a low cluster when it is at least 2.5x below the
   rest; it counts as floor when its readings are interleaved with active
   readings, when the remaining active span is under 14 days, or when the
   gap is at least 8x.
3. Rules A/B: fewer than 15 active readings, or an active span under 14
   days, means `insufficient_data`.
4. Baseline and end level come from the densest value-cluster (mode) of
   the first / last quarter of active readings, robust to brief
   transients and to recurring operating levels; the departure threshold
   adapts to the noise of consecutive readings (lag-1 and lag-2).
5. Rule C: a clear upward departure confined to the last 2-5 active
   readings, ending less than 7 days after the midpoint between the last
   pre-departure reading and the first elevated tail reading, and not
   right after a restart gap, means `insufficient_data`.
6. Spikes are found on the readings themselves (a run of elevated
   readings, allowing up to two below-threshold readings inside for a
   second operating level, followed by a return toward baseline). A run
   that peaks at its start and decays monotonically is a restart
   transient, not a spike.
7. Otherwise: a level that jumps and then stays is `step_stable`; a level
   that keeps rising after a kink in slope is `sustained_rise` (onset from
   a linear extrapolation back to baseline, checked against the midpoint
   between the last baseline reading and the first elevated one); a slow
   steady climb with no kink is drift, hence `no_change`.

## Verification

- All 8 public dev examples pass the kit's shipped checker
  (`examples/reference/checker/main.ts`): 8/8, labels and onset times.
- 12 synthetic cases (rules A/B/C, drift, small step, step with floor
  gaps, spike, restart transient, two-stage / slow / decelerating rises,
  strictly alternating operating levels) all classify as expected.
- Two runs over the dev examples are byte-identical.
- A 30,000-reading case runs in ~0.2s (time cap 1.2s per case).

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```
