# Memristor Tester v2 — Keithley 2450

Desktop application for screening and characterising TiN/HZO/TiN (and similar)
memristors with a Keithley 2450 SourceMeter. Version 2 adds the measurement
protocol from the analysis of the first ~600 runs: separate SET and RESET
current limits, dedicated low-voltage reads, a forming search that stops at the
first jump, endurance and retention modes, and file names that keep **sample,
device, run and cycle** apart.

---

## Connecting (unchanged from v1)

1. Connect the 2450 by USB or LAN.
2. Type the VISA resource string, e.g. `USB0::0x05E6::0x2450::04448984::INSTR`
   or `TCPIP0::10.1.198.37::inst0::INSTR`.
3. Untick **Simulation mode** and press **Connect**.
4. Probes: FORCE HI (red) and FORCE LO (black/green), 2-wire.

Same library (PyVISA + pyvisa-py or NI-VISA), same field, same button. Leave
Simulation ticked to try every mode without hardware; simulated runs are saved
with a `SIM_` prefix so they can never be mixed with real data.

```bash
pip install -r requirements.txt
python gui.py
```

---

## Before every run: identify the sample and the pad

| Field | Example | Why |
|---|---|---|
| Holder / position | 3 / 5 → sample ID **H3-S5** | 5 holders × 9 samples |
| Stack | 30/10/30 | thickness |
| Hf:Zr ratio | 1:1 | three ratios exist (thesis) |
| Anneal | 550 | RTA °C |
| **Device / pad ID** (required) | P07 | use the same ID whenever you come back to the same pad |
| Pad area | 7850 µm² | area scaling test |
| Bottom contact | pad-to-pad / paste-to-pad | paste on HZO adds a series capacitor |
| Series resistor | 4700 Ω | subtracted from R; strongly recommended (limits overshoot) |

The app numbers runs per pad (R001, R002, …) from `data/device_log.csv`, so
repeated runs on one pad are never counted as new devices. It also shows the
sample's median pristine resistance once pads have been measured.

---

## Measurement modes

| Mode | What it does | Default settings |
|---|---|---|
| **Screening** | one button per pad: pristine read → forming search → RESET search → 10 SET/RESET cycles → one verdict | see below |
| **Noise floor** | probe **lifted**, 0 V, 200 points at the read NPLC. Fills "Noise floor"; reads must be 10× above it | |
| **Read only** | averaged read at V_read; tick "pristine" on a fresh pad; 100 repeats = read-disturb check | 0.2 V, 10 points, NPLC 1 |
| **Forming search** | 0 → +V → 0 sweeps, read after each, V += step. The sweep stops **the moment** the current hits the limit or jumps ×10. Stops when R drops ×10 | 1.5 → 5 V, 0.2 V steps, 10 µA |
| **RESET search** | 0 → −V → 0 sweeps with a **high** limit, read after each, stops when R rises ×5 | −0.5 → −2.5 V, 1 mA |
| **SET/RESET cycling** | SET sweep → READ → RESET sweep → READ, N times. R_ON, R_OFF and ratio come only from reads. Pass = ratio ≥ 3 in both directions. Stops after 5 failures in a row | SET 1.5 V @ 100 µA, RESET −1.5 V @ 1 mA |
| **Retention** | reads at log-spaced times (or every N s) with 0 V or output off between | 10 s → 3600 s |
| **Classic loop** | the v1 0 → +V → 0 → −V → 0 loop for comparison, now with an optional separate negative-half limit and the four-read test instead of the compliance-limited Ron | |

**Settings shared by all modes:** read voltage (0.2 V), points per read (10),
read NPLC (1), read limit, settle time, sweep step (0.02 V), sweep delay, sweep
NPLC (0.1), noise floor, trust factor (10×), and an option to fix the current
range at the limit during sweeps (can make the limit react faster at SET).

### Suggested workflow for the 45 × 5 screen

1. Once per session: **Noise floor** with the probe lifted.
2. For each pad: enter holder, position and pad ID, run **Screening**.
3. Read the verdict (also written to `device_log.csv`):
   `reversible switching`, `unstable switching`, `stuck ON`,
   `not formed`, `volatile only`, `damaged/shorted before test`.
4. On pads with `reversible switching`: **SET/RESET cycling** with 50–100
   cycles at the V_SET / V_RESET from screening, then **Retention** in ON and in
   OFF.
5. Compare conditions from `device_log.csv` (one line per run, one verdict per
   pad) instead of from individual sweep files.

The "shorted" threshold uses the sample's median pristine R ÷ 100 once 3 pads
on that sample are measured, and a fixed 10 kΩ before that.

---

## Files

```
data/
  device_log.csv                                one line per run, all samples
  H3-S5_30-10-30_HZO1-1_550C/
    P07/
      run_info__<run_id>.csv     identity + every setting + result
      iv_data__<run_id>.csv      every point: cycle, step (FORM/SET/RESET/READ),
                                 programmed V, measured V, I, limit, in_compliance
      reads__<run_id>.csv        every averaged read: V, I mean/std, R, above_noise
      parameters__<run_id>.csv   one line per cycle / forming step / RESET step
```

`run_id` example: `H3-S5_30-10-30_HZO1-1_550C_P07_CYCLING_100uA_R003_20261207_143012`.

`iv_data__` keeps the v1 columns (`sample_name`, `run_id`, `cycle_index`,
`timestamp`, `voltage_V`, `current_A`), so old analysis scripts still read it.

---

## What changed and why

| Problem in v1 | Fix in v2 |
|---|---|
| One current limit for the whole ± loop, so RESET could never get enough current | separate SET and RESET limits; RESET default 1 mA |
| The sweep kept going after the jump and overgrew the filament | forming and SET sweeps stop at the limit or at a ×10 jump |
| Ron taken where the current sits at the limit (= V / limit) | R only from separate reads; points at the limit are never used |
| No dedicated read | averaged read at 0.2 V, NPLC 1, between every step |
| NPLC 0.1 everywhere: 50 Hz hum buried small currents | read NPLC 1; noise-floor mode; reads below 10× noise are flagged |
| `*RST` sent before every cycle | configured once per run; between steps only the limit / NPLC change |
| Programmed voltage saved, not the real one | source readback stored as `voltage_meas_V` |
| Retention checkbox did nothing | real retention mode |
| `pole.py` used a 2400 command for the limit | uses `:SOUR:VOLT:ILIM` |
| Files said only date and time | holder, position, stack, ratio, anneal, pad, run number in every name and row |
| Simulated runs looked like real data | `SIM_` prefix on files and folders |

Hardware recommendations the software cannot fix on its own: a 1–10 kΩ resistor
in series at the probe (limits the overshoot current at SET), short cables, a
real bottom contact (scratch through the HZO or use pad-to-pad) instead of
paste on the film, and a closed grounded box for low-current reads.

---

## Testing

```bash
python -m pytest tests -q
```

The tests run every protocol against the simulator (`SimulatedKeithley`). The
simulator is only a test double: its switching voltages and resistances are
made up and say nothing about real devices.

## Project structure

```
gui.py                  window, modes, live plots
protocols.py            read / sweep primitives and all measurement protocols
keithley_controller.py  Keithley 2450 SCPI driver (same connection as v1) + simulator
data_analysis.py        four-read analysis, Vset/Vreset detection
data_store.py           file naming, run numbering, device_log.csv
pole.py                 hold a constant voltage (manual stress)
tests/                  headless tests with the simulator
```

## License

MIT License.
