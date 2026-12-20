"""
protocols.py
============
Measurement protocols for TiN/HZO/TiN memristors, built from the measurement
recommendations (Keithley memory-testing application note; Lanza et al. 2019
and 2021 characterisation standards; Shrestha et al. 2018 on overshoot).

Building blocks
---------------
READ   hold a small voltage (default +0.2 V) and average N points at NPLC 1.
       R = V/I − R_series. Too small to move ions, so it does not change the
       state. Flagged if the current is not 10× above the measured noise floor.
SWEEP  one-polarity sweep 0 → ±V → 0 with ITS OWN current limit, optionally
       stopping immediately when the current reaches the limit or jumps
       (so a fresh filament is not overgrown).

Protocols (each is one "run" in the files)
------------------------------------------
noise      probe lifted, 0 V: measures the noise floor.
read       one or many reads (pristine check, read-disturb check).
forming    positive-only sweeps from V_start in small steps, read after each,
           stop as soon as R drops by `drop_factor`.
reset      negative-only sweeps with a HIGH limit, read after each, stop when R
           rises by `rise_factor`.
cycling    SET sweep → READ → RESET sweep → READ, N times; per-cycle R_ON,
           R_OFF, ratio, pass/fail; stops after K consecutive failures.
retention  reads at fixed or log-spaced times with 0 V (or output off)
           between them.
screening  pristine read → forming → reset search → short cycling, with one
           verdict per device. This is the protocol for the 45 × 5 screen.
classic    the old 0 → +V → 0 → −V → 0 loop, kept for comparison; now with an
           optional separate limit for the negative half and four-read
           analysis instead of the compliance-limited Ron.

All protocols are plain Python (no Qt) so they can be tested headless with the
SimulatedKeithley.
"""

import logging
import math
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional

import numpy as np

from data_analysis import (IVData, ParameterExtractor, in_compliance,
                           median_or_none, safe_resistance)

logger = logging.getLogger(__name__)


class StopRequested(Exception):
    pass


# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class CommonSettings:
    sweep_step: float = 0.02      # V
    delay: float = 0.01           # s per sweep point
    nplc_sweep: float = 0.1
    v_read: float = 0.2           # V
    n_read: int = 10              # points averaged per read
    nplc_read: float = 1.0
    ilim_read: float = 1e-3       # A, limit during reads (should never be hit)
    settle_read: float = 0.05     # s before a read starts
    series_r: float = 0.0         # Ω, external series resistor (subtracted)
    noise_floor: float = 0.0      # A, std of the noise; 0 = not measured
    noise_factor: float = 10.0    # read must be this × above the noise floor
    fixed_range_sweeps: bool = False   # fix I-range to the limit during sweeps

    def as_dict(self):
        return asdict(self)


class Callbacks:
    """Override any of these; the GUI forwards them to Qt signals."""

    def point(self, v: float, i: float, step: str, cycle: int): ...
    def read(self, read: Dict): ...
    def record(self, rec: Dict): ...
    def log(self, msg: str): logger.info(msg)
    def status(self, msg: str): ...


# ═══════════════════════════════════════════════════════════════════════════════
class MeasurementSession:
    """Owns the instrument during one run. Use as: begin() … end()."""

    def __init__(self, instrument, settings: CommonSettings, recorder=None,
                 callbacks: Optional[Callbacks] = None,
                 should_stop: Callable[[], bool] = lambda: False):
        self.inst = instrument
        self.s = settings
        self.rec = recorder
        self.cb = callbacks or Callbacks()
        self.should_stop = should_stop
        self._ilim = None
        self._nplc = None
        self._range = None
        self._step_index = 0
        self._t0 = time.monotonic()

    # ── setup ────────────────────────────────────────────────────────────────
    def begin(self, ilim: float):
        self.inst.configure(ilim, self.s.nplc_sweep)
        self._ilim, self._nplc, self._range = ilim, self.s.nplc_sweep, None
        self.inst.set_voltage(0.0)
        self.inst.output_on()

    def end(self):
        try:
            self.inst.set_voltage(0.0)
            time.sleep(0.02)
            self.inst.output_off()
        except Exception as exc:                       # noqa: BLE001
            logger.warning(f"Could not switch output off cleanly: {exc}")

    def t(self) -> float:
        return time.monotonic() - self._t0

    def check_stop(self):
        if self.should_stop():
            raise StopRequested()

    def _set_ilim(self, ilim):
        if ilim != self._ilim:
            self.inst.set_compliance(ilim)
            self._ilim = ilim

    def _set_nplc(self, nplc):
        if nplc != self._nplc:
            self.inst.set_nplc(nplc)
            self._nplc = nplc

    def _set_range(self, rng):
        if rng != self._range:
            self.inst.set_current_range(rng)
            self._range = rng

    def _measure(self):
        if hasattr(self.inst, "measure_vi"):
            vm, i = self.inst.measure_vi()
        else:
            vm, i = float("nan"), self.inst.measure_current()
        return float(vm), float(i)

    def _sleep(self, seconds: float):
        end = time.monotonic() + seconds
        while True:
            self.check_stop()
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.2))

    # ── READ ─────────────────────────────────────────────────────────────────
    def read(self, label: str, cycle: int = 0, v_read: Optional[float] = None) -> Dict:
        self.check_stop()
        s = self.s
        vr = s.v_read if v_read is None else v_read
        self._set_range(None)
        self._set_nplc(s.nplc_read)
        self._set_ilim(s.ilim_read)
        self.inst.set_voltage(vr)
        if s.settle_read > 0:
            time.sleep(s.settle_read)
        self._step_index += 1
        currents, vms = [], []
        for _ in range(max(1, int(s.n_read))):
            vm, i = self._measure()
            currents.append(i)
            vms.append(vm)
            if self.rec:
                self.rec.add_point(cycle=cycle, step="READ", step_index=self._step_index,
                                   v=vr, v_meas=vm, i=i, ilim=s.ilim_read,
                                   comp=bool(in_compliance([i], s.ilim_read)[0]), t=self.t())
        self.inst.set_voltage(0.0)
        cur = np.asarray(currents)
        i_mean = float(np.mean(cur))
        i_std = float(np.std(cur, ddof=1)) if len(cur) > 1 else 0.0
        vm_arr = np.asarray(vms)
        v_meas = float(np.nanmean(vm_arr)) if np.isfinite(vm_arr).any() else float("nan")
        v_used = v_meas if np.isfinite(v_meas) else vr
        r = safe_resistance(v_used, i_mean)
        r_dev = safe_resistance(v_used, i_mean, s.series_r)
        above = None
        if s.noise_floor and s.noise_floor > 0:
            above = abs(i_mean) >= s.noise_factor * s.noise_floor
        comp = bool(in_compliance([i_mean], s.ilim_read)[0])
        out = {"cycle_index": cycle, "label": label, "time_s": self.t(),
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "v_read_V": vr, "v_meas_V": v_meas, "i_mean_A": i_mean,
               "i_std_A": i_std, "n": len(cur), "nplc": s.nplc_read,
               "r_ohm": r, "r_device_ohm": r_dev, "above_noise": above,
               "in_compliance": comp}
        if self.rec:
            self.rec.add_read(out)
        self.cb.read(out)
        return out

    def effective_r(self, read: Dict) -> float:
        """
        Resistance used for decisions. If the current is below the noise
        floor, the true R is only known to be ≥ V / (factor × noise), so that
        lower bound is used (conservative). Undefined → +inf.
        """
        r = read.get("r_device_ohm")
        if read.get("above_noise") is False and self.s.noise_floor > 0:
            lb = abs(read["v_read_V"]) / (self.s.noise_factor * self.s.noise_floor)
            return max(lb, r or 0.0)
        return r if r else float("inf")

    # ── SWEEP ────────────────────────────────────────────────────────────────
    def _waveform(self, peak: float) -> np.ndarray:
        step = abs(self.s.sweep_step)
        n = max(2, int(round(abs(peak) / step)))
        up = np.linspace(0, peak, n + 1)
        return np.concatenate([up, up[::-1][1:]])

    def sweep(self, peak: float, ilim: float, step: str, cycle: int = 0,
              stop_on_compliance: bool = False,
              stop_on_jump: Optional[float] = None) -> Dict:
        """
        0 → peak → 0 at limit `ilim`. If stop_on_compliance / stop_on_jump
        triggers on the way out, the voltage goes straight back to 0 V.
        Returns the measured arrays plus the switching point.
        """
        self.check_stop()
        s = self.s
        self._set_nplc(s.nplc_sweep)
        self._set_ilim(ilim)
        self._set_range(ilim if s.fixed_range_sweeps else None)
        wf = self._waveform(peak)
        n_out = (len(wf) + 1) // 2
        self._step_index += 1
        vs, vms, cur = [], [], []
        v_switch, stopped_early, k_switch = None, False, None
        floor = max(s.noise_factor * s.noise_floor, 1e-10)
        try:
            for k, v in enumerate(wf):
                self.check_stop()
                self.inst.set_voltage(float(v))
                if s.delay > 0:
                    time.sleep(s.delay)
                vm, i = self._measure()
                comp = bool(in_compliance([i], ilim)[0])
                vs.append(float(v)); vms.append(vm); cur.append(i)
                if self.rec:
                    self.rec.add_point(cycle=cycle, step=step, step_index=self._step_index,
                                       v=float(v), v_meas=vm, i=i, ilim=ilim, comp=comp,
                                       t=self.t())
                self.cb.point(float(v), i, step, cycle)
                if k < n_out and v_switch is None:
                    jump = False
                    if stop_on_jump and k >= 3:
                        prev = max(abs(x) for x in cur[-4:-1])
                        jump = abs(i) >= stop_on_jump * max(prev, 1e-15) and abs(i) > floor
                    if comp or jump:
                        v_switch, k_switch = float(v), k
                        if (comp and stop_on_compliance) or jump:
                            stopped_early = True
                            break
        finally:
            self.inst.set_voltage(0.0)
        cur_a = np.asarray(cur)
        out_branch = np.abs(cur_a[:min(n_out, len(cur_a))])
        return {"v": vs, "v_meas": vms, "i": cur, "peak": peak, "ilim": ilim,
                "v_switch": v_switch, "k_switch": k_switch,
                "stopped_early": stopped_early,
                "compliance_hit": bool(in_compliance(cur_a, ilim).any()) if len(cur_a) else False,
                "i_max": float(out_branch.max()) if len(out_branch) else None}


def reset_voltage_from_sweep(sw: Dict, drop: float = 2.0) -> Optional[float]:
    """Voltage of the current maximum on the outgoing branch if |I| then falls
    by `drop` before the peak voltage: where the filament broke."""
    v, i = np.asarray(sw["v"]), np.abs(np.asarray(sw["i"]))
    n_out = int(np.argmax(np.abs(v))) + 1 if len(v) else 0
    if n_out < 3:
        return None
    k = int(np.argmax(i[:n_out]))
    if k < n_out - 1 and i[k] > 0 and i[k + 1:n_out].min() * drop <= i[k]:
        return float(v[k])
    return None


def _fmt_r(r) -> str:
    if r is None or not np.isfinite(r):
        return "n/a"
    for unit, scale in (("GΩ", 1e9), ("MΩ", 1e6), ("kΩ", 1e3)):
        if abs(r) >= scale:
            return f"{r / scale:.3g} {unit}"
    return f"{r:.3g} Ω"


def _ratio(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b <= 0:
        return None
    return a / b


# ═══════════════════════════════════════════════════════════════════════════════
#  Protocols. Each returns a summary dict (keys match device_log.csv columns).
# ═══════════════════════════════════════════════════════════════════════════════
def run_noise(sess: MeasurementSession, n_points: int = 200, v: float = 0.0) -> Dict:
    s = sess.s
    sess.cb.log(f"Noise floor: {n_points} points at {v} V, NPLC {s.nplc_read}. "
                "The probe should be LIFTED from the pad.")
    sess._set_nplc(s.nplc_read)
    sess._set_ilim(s.ilim_read)
    sess.inst.set_voltage(v)
    cur = []
    for k in range(n_points):
        sess.check_stop()
        vm, i = sess._measure()
        cur.append(i)
        if sess.rec:
            sess.rec.add_point(cycle=0, step="NOISE", step_index=1, v=v, v_meas=vm, i=i,
                               ilim=s.ilim_read, comp=False, t=sess.t())
        sess.cb.point(float(k), i, "NOISE", 0)
    sess.inst.set_voltage(0.0)
    cur = np.asarray(cur)
    std = float(np.std(cur, ddof=1))
    summ = {"noise_floor_A": std, "noise_mean_A": float(np.mean(cur)),
            "noise_p2p_A": float(np.ptp(cur)),
            "verdict": f"noise std {std:.3g} A → trust reads above {s.noise_factor * std:.3g} A"}
    sess.cb.log(summ["verdict"])
    return summ


def run_read(sess: MeasurementSession, repeats: int = 1, interval: float = 0.0,
             pristine: bool = False) -> Dict:
    label = "pristine" if pristine else "read"
    reads = []
    for k in range(1, repeats + 1):
        r = sess.read(label, cycle=k)
        reads.append(r)
        sess.cb.log(f"Read {k}/{repeats}: I = {r['i_mean_A']:.4g} A, "
                    f"R = {_fmt_r(r['r_device_ohm'])}"
                    + ("" if r["above_noise"] is not False else "  (below noise floor)"))
        if k < repeats and interval > 0:
            sess._sleep(interval)
    rs = [x["r_device_ohm"] for x in reads]
    med = median_or_none(rs)
    summ = {"verdict": f"R = {_fmt_r(med)}", "r_read_median_ohm": med}
    if pristine:
        summ["r_pristine_ohm"] = med
    if repeats > 1 and rs[0] and rs[-1]:
        drift = rs[-1] / rs[0]
        summ["read_drift_last_over_first"] = drift
        summ["verdict"] += (f"; drift ×{drift:.3g} over {repeats} reads"
                            + (" (read is safe)" if 0.8 <= drift <= 1.25
                               else " (read disturbs the state, lower V_read)"))
    if reads and all(x["above_noise"] is False for x in reads):
        summ["verdict"] += " (below noise floor: R is a lower bound)"
    return summ


def run_forming(sess: MeasurementSession, polarity: int = +1, v_start: float = 1.5,
                v_step: float = 0.2, v_limit: float = 5.0, ilim: float = 10e-6,
                drop_factor: float = 10.0, stop_on_jump: Optional[float] = 10.0,
                initial_read: Optional[Dict] = None) -> Dict:
    pol = 1 if polarity >= 0 else -1
    r0_read = initial_read or sess.read("before_forming")
    r0 = sess.effective_r(r0_read)
    sess.cb.log(f"Forming: start R = {_fmt_r(r0)}; sweeps 0 → {pol * v_start:+.2f} V … "
                f"{pol * v_limit:+.2f} V, step {v_step} V, limit {ilim:.3g} A")
    v_peak, k = v_start, 0
    formed, v_form, r_after, volatile_hits = False, None, None, 0
    while v_peak <= v_limit + 1e-9:
        k += 1
        sess.cb.status(f"FORM step {k}: 0 → {pol * v_peak:+.2f} V")
        sw = sess.sweep(pol * v_peak, ilim, "FORM", cycle=k,
                        stop_on_compliance=True, stop_on_jump=stop_on_jump)
        rd = sess.read("after_form_step", cycle=k)
        r_after = sess.effective_r(rd)
        drop = _ratio(r0, r_after)
        dropped = r_after <= r0 / drop_factor
        note = ""
        if (sw["compliance_hit"] or sw["stopped_early"]) and not dropped:
            volatile_hits += 1
            note = "limit/jump reached but read unchanged (volatile)"
        rec = {"record": "FORM_STEP", "cycle_index": k, "v_peak_V": pol * v_peak,
               "v_switch_V": sw["v_switch"], "stopped_early": sw["stopped_early"],
               "compliance_hit": sw["compliance_hit"], "i_max_A": sw["i_max"],
               "r_before_ohm": r0, "r_after_ohm": r_after, "drop_factor": drop,
               "formed": dropped, "note": note}
        if sess.rec:
            sess.rec.add_cycle(rec)
        sess.cb.record(rec)
        sess.cb.log(f"  step {k}: peak {pol * v_peak:+.2f} V, R after = {_fmt_r(r_after)}"
                    f" (÷{drop:.3g})" if drop else f"  step {k}: peak {pol * v_peak:+.2f} V")
        if note:
            sess.cb.log("  " + note)
        if dropped:
            formed = True
            v_form = sw["v_switch"] if sw["v_switch"] is not None else pol * v_peak
            break
        v_peak = round(v_peak + v_step, 6)
    if formed:
        verdict = f"formed at {v_form:+.2f} V (R {_fmt_r(r0)} → {_fmt_r(r_after)})"
    elif volatile_hits:
        verdict = (f"not formed up to {pol * v_limit:+.2f} V; {volatile_hits} volatile "
                   "events: try the next pad with a higher limit")
    else:
        verdict = f"not formed up to {pol * v_limit:+.2f} V"
    sess.cb.log("Forming result: " + verdict)
    return {"formed": formed, "v_form_V": v_form, "r_before_form_ohm": r0,
            "r_after_form_ohm": r_after, "verdict": verdict}


def run_reset_search(sess: MeasurementSession, polarity: int = -1, v_start: float = 0.5,
                     v_step: float = 0.2, v_limit: float = 2.5, ilim: float = 1e-3,
                     rise_factor: float = 5.0, initial_read: Optional[Dict] = None) -> Dict:
    pol = -1 if polarity < 0 else 1
    r_on_read = initial_read or sess.read("before_reset_search")
    r_on = sess.effective_r(r_on_read)
    sess.cb.log(f"RESET search: start R = {_fmt_r(r_on)}; sweeps 0 → {pol * v_start:+.2f} … "
                f"{pol * v_limit:+.2f} V, limit {ilim:.3g} A")
    v_peak, k = v_start, 0
    found, v_reset, r_after = False, None, None
    while v_peak <= v_limit + 1e-9:
        k += 1
        sess.cb.status(f"RESET step {k}: 0 → {pol * v_peak:+.2f} V")
        sw = sess.sweep(pol * v_peak, ilim, "RESET", cycle=k)
        rd = sess.read("after_reset_step", cycle=k)
        r_after = sess.effective_r(rd)
        rise = _ratio(r_after, r_on)
        ok = rise is not None and rise >= rise_factor
        v_sw = reset_voltage_from_sweep(sw)
        rec = {"record": "RESET_STEP", "cycle_index": k, "v_peak_V": pol * v_peak,
               "v_switch_V": v_sw, "compliance_hit": sw["compliance_hit"],
               "i_max_A": sw["i_max"], "r_before_ohm": r_on, "r_after_ohm": r_after,
               "rise_factor": rise, "reset": ok}
        if sess.rec:
            sess.rec.add_cycle(rec)
        sess.cb.record(rec)
        sess.cb.log(f"  step {k}: peak {pol * v_peak:+.2f} V, R after = {_fmt_r(r_after)}"
                    + (f" (×{rise:.3g})" if rise else ""))
        if ok:
            found = True
            v_reset = v_sw if v_sw is not None else pol * v_peak
            break
        v_peak = round(v_peak + v_step, 6)
    verdict = (f"RESET at {v_reset:+.2f} V (R {_fmt_r(r_on)} → {_fmt_r(r_after)})" if found
               else f"no RESET down to {pol * v_limit:+.2f} V at {ilim:.3g} A (stuck ON)")
    sess.cb.log("RESET search result: " + verdict)
    return {"reset_found": found, "v_reset_V": v_reset, "r_on_before_reset_ohm": r_on,
            "r_after_reset_ohm": r_after, "verdict": verdict}


def run_cycling(sess: MeasurementSession, v_set: float = 1.5, ilim_set: float = 100e-6,
                v_reset: float = 1.5, ilim_reset: float = 1e-3, n_cycles: int = 50,
                set_polarity: int = +1, min_ratio: float = 3.0, max_consecutive_fail: int = 5,
                stop_set_on_compliance: bool = True, initial_read: Optional[Dict] = None) -> Dict:
    pol = 1 if set_polarity >= 0 else -1
    first = initial_read or sess.read("initial", cycle=0)
    r_prev = sess.effective_r(first)
    sess.cb.log(f"Cycling: SET 0 → {pol * abs(v_set):+.2f} V @ {ilim_set:.3g} A, "
                f"RESET 0 → {-pol * abs(v_reset):+.2f} V @ {ilim_reset:.3g} A, "
                f"reads at {sess.s.v_read} V, {n_cycles} cycles")
    rows: List[Dict] = []
    consecutive = 0
    stop_reason = ""
    for c in range(1, n_cycles + 1):
        sess.cb.status(f"Cycle {c}/{n_cycles}: SET")
        sw_s = sess.sweep(pol * abs(v_set), ilim_set, "SET", cycle=c,
                          stop_on_compliance=stop_set_on_compliance)
        rd_on = sess.read("after_SET", cycle=c)
        sess.cb.status(f"Cycle {c}/{n_cycles}: RESET")
        sw_r = sess.sweep(-pol * abs(v_reset), ilim_reset, "RESET", cycle=c)
        rd_off = sess.read("after_RESET", cycle=c)
        r_on, r_off = sess.effective_r(rd_on), sess.effective_r(rd_off)
        set_ok = r_on * min_ratio <= r_prev
        reset_ok = r_off >= r_on * min_ratio
        ok = bool(set_ok and reset_ok)
        rec = {"record": "CYCLE", "cycle_index": c,
               "vset": sw_s["v_switch"], "vreset": reset_voltage_from_sweep(sw_r),
               "ron": r_on, "roff": r_off, "on_off_ratio": _ratio(r_off, r_on),
               "set_stopped_early": sw_s["stopped_early"], "i_max_set_A": sw_s["i_max"],
               "i_max_reset_A": sw_r["i_max"],
               "reset_hit_limit": sw_r["compliance_hit"],
               "ron_above_noise": rd_on["above_noise"], "roff_above_noise": rd_off["above_noise"],
               "set_ok": set_ok, "reset_ok": reset_ok, "switching": ok}
        rows.append(rec)
        if sess.rec:
            sess.rec.add_cycle(rec)
        sess.cb.record(rec)
        sess.cb.log(f"Cycle {c}: R_ON {_fmt_r(r_on)}, R_OFF {_fmt_r(r_off)}, "
                    f"ratio {rec['on_off_ratio'] or 0:.3g} → {'PASS' if ok else 'fail'}"
                    + ("" if set_ok else " (no SET)") + ("" if reset_ok else " (no RESET)"))
        r_prev = r_off
        consecutive = 0 if ok else consecutive + 1
        if max_consecutive_fail and consecutive >= max_consecutive_fail:
            stop_reason = f"stopped after {consecutive} failed cycles in a row"
            sess.cb.log(stop_reason)
            break
    return summarize_cycles(rows, stop_reason, sess.s.noise_floor > 0)


def summarize_cycles(rows: List[Dict], stop_reason: str = "", noise_known: bool = False) -> Dict:
    n = len(rows)
    n_pass = sum(1 for r in rows if r["switching"])
    n_set = sum(1 for r in rows if r["set_ok"])
    n_reset = sum(1 for r in rows if r["reset_ok"])
    passed = [r for r in rows if r["switching"]]
    src = passed or rows
    ron = median_or_none([r["ron"] for r in src])
    roff = median_or_none([r["roff"] for r in src])
    ratio = median_or_none([r["on_off_ratio"] for r in src])
    # endurance = index of last cycle in the first unbroken run of passes
    endurance = 0
    for r in rows:
        if not r["switching"]:
            break
        endurance += 1
    if n == 0:
        verdict = "no cycles completed"
    elif n_pass >= 3 and n_pass >= 0.5 * n:
        verdict = (f"reversible switching: {n_pass}/{n} cycles pass"
                   + (f", median ratio {ratio:.3g}" if ratio else ""))
    elif n_pass > 0:
        verdict = f"unstable switching: {n_pass}/{n} cycles pass"
    elif n_set > 0 and n_reset == 0:
        verdict = "stuck ON: SET works but RESET never does"
    elif n_set == 0 and n_reset == 0:
        verdict = (f"no switching: R stays at about {_fmt_r(ron)} (if that is low the pad is "
                   "stuck ON: raise the RESET limit/voltage; if high it is not formed)")
    elif n_set == 0:
        verdict = "no SET: resistance never dropped"
    else:
        verdict = "no switching"
    if noise_known and rows and all(r.get("roff_above_noise") is False for r in rows):
        verdict += " (R_OFF below noise floor: ratio is a lower bound)"
    if stop_reason:
        verdict += f"; {stop_reason}"
    return {"n_cycles_done": n, "n_cycles_pass": n_pass, "endurance_cycles": endurance,
            "r_on_median_ohm": ron, "r_off_median_ohm": roff, "ratio_median": ratio,
            "v_set_V": median_or_none([r["vset"] for r in src]),
            "v_reset_V": median_or_none([r["vreset"] for r in src]),
            "verdict": verdict}


def retention_times(interval: float, duration: float, log_spacing: bool) -> List[float]:
    if duration <= 0:
        return [0.0]
    if not log_spacing:
        n = int(duration // max(interval, 1e-3))
        return [k * interval for k in range(n + 1)]
    start = max(interval, 1.0)
    n = max(2, int(math.ceil(10 * math.log10(duration / start))) + 1)
    ts = [0.0] + list(np.geomspace(start, duration, n))
    return sorted(set(round(t, 3) for t in ts))


def run_retention(sess: MeasurementSession, interval: float = 10.0, duration: float = 3600.0,
                  log_spacing: bool = True, output_off_between: bool = False) -> Dict:
    times = retention_times(interval, duration, log_spacing)
    sess.cb.log(f"Retention: {len(times)} reads over {duration:.0f} s "
                f"({'log' if log_spacing else 'linear'} spacing), "
                f"{'output OFF' if output_off_between else '0 V'} between reads")
    t0 = time.monotonic()
    reads = []
    for k, t_target in enumerate(times):
        wait = t_target - (time.monotonic() - t0)
        if wait > 0:
            if output_off_between:
                sess.inst.output_off()
            sess._sleep(wait)
            if output_off_between:
                sess.inst.set_voltage(0.0)
                sess.inst.output_on()
        sess.cb.status(f"Retention read {k + 1}/{len(times)} at t = {t_target:.0f} s")
        rd = sess.read("retention", cycle=k + 1)
        rd["t_retention_s"] = time.monotonic() - t0
        reads.append(rd)
        sess.cb.log(f"t = {rd['t_retention_s']:.1f} s: R = {_fmt_r(rd['r_device_ohm'])}")
    r_first = reads[0]["r_device_ohm"] if reads else None
    r_last = reads[-1]["r_device_ohm"] if reads else None
    drift = _ratio(r_last, r_first)
    if drift is None:
        verdict = "retention: undefined (no current)"
    elif 0.5 <= drift <= 2.0:
        verdict = f"state kept: R changed ×{drift:.3g} over {duration:.0f} s"
    else:
        verdict = f"state drifted: R changed ×{drift:.3g} over {duration:.0f} s"
    return {"r_first_ohm": r_first, "r_last_ohm": r_last, "retention_drift": drift,
            "verdict": verdict}


def run_classic(sess: MeasurementSession, vmax: float = 3.0, ilim: float = 1e-3,
                ilim_neg: Optional[float] = None, n_cycles: int = 10,
                v_analysis: float = 0.5) -> Dict:
    """Old-style bipolar loop, kept for comparison with earlier data."""
    ilim_neg = ilim_neg or ilim
    ext = ParameterExtractor(v_read=v_analysis, series_r=sess.s.series_r)
    rows = []
    for c in range(1, n_cycles + 1):
        sess.cb.status(f"Classic loop {c}/{n_cycles}")
        iv = IVData(cycle_index=c, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
        for peak, lim, name in ((abs(vmax), ilim, "LOOP+"), (-abs(vmax), ilim_neg, "LOOP-")):
            sw = sess.sweep(peak, lim, name, cycle=c)
            for v, i in zip(sw["v"], sw["i"]):
                if iv.voltages and v == 0.0 and iv.voltages[-1] == 0.0:
                    continue      # avoid a duplicate 0 V point between halves
                iv.add_point(v, i, lim)
        p = ext.extract(iv)
        rec = {"record": "LOOP", **asdict(p)}
        rows.append(rec)
        if sess.rec:
            sess.rec.add_cycle(rec)
        sess.cb.record(rec)
        sess.cb.log(f"Loop {c}: R1..R4 = {_fmt_r(p.r_read1)}, {_fmt_r(p.r_read2)}, "
                    f"{_fmt_r(p.r_read3)}, {_fmt_r(p.r_read4)}; SET {p.set_ok}, "
                    f"STORED {p.stored_ok}, RESET {p.reset_ok}")
    n_pass = sum(1 for r in rows if r["switching"])
    return {"n_cycles_done": len(rows), "n_cycles_pass": n_pass,
            "r_on_median_ohm": median_or_none([r["ron"] for r in rows]),
            "r_off_median_ohm": median_or_none([r["roff"] for r in rows]),
            "ratio_median": median_or_none([r["on_off_ratio"] for r in rows]),
            "v_set_V": median_or_none([r["vset"] for r in rows]),
            "v_reset_V": median_or_none([r["vreset"] for r in rows]),
            "verdict": f"classic loop: {n_pass}/{len(rows)} loops pass the 4-read test"}


@dataclass
class ScreeningSettings:
    short_factor: float = 100.0         # pad is suspicious if R < sample median / this
    short_abs_ohm: float = 1e4          # fallback threshold before 3 pads are known
    form_v_start: float = 1.5
    form_v_step: float = 0.2
    form_v_limit: float = 5.0
    form_ilim: float = 10e-6
    form_drop_factor: float = 10.0
    reset_v_start: float = 0.5
    reset_v_step: float = 0.2
    reset_v_limit: float = 2.5
    reset_ilim: float = 1e-3
    reset_rise_factor: float = 5.0
    set_ilim: float = 100e-6
    reset_overdrive: float = 0.2        # V beyond the found RESET voltage
    n_cycles: int = 10
    min_ratio: float = 3.0
    polarity: int = +1                  # SET / forming polarity


def run_screening(sess: MeasurementSession, p: ScreeningSettings,
                  sample_pristine_median: Optional[float] = None,
                  n_known: int = 0) -> Dict:
    out: Dict = {}
    sess.cb.status("Pristine read")
    pr = sess.read("pristine", cycle=0)
    r_pr = sess.effective_r(pr)
    out["r_pristine_ohm"] = pr["r_device_ohm"]
    if sample_pristine_median and n_known >= 3:
        thr = sample_pristine_median / p.short_factor
        basis = f"sample median {_fmt_r(sample_pristine_median)} ÷ {p.short_factor:g}"
    else:
        thr = p.short_abs_ohm
        basis = f"fixed {_fmt_r(thr)} (fewer than 3 pads measured on this sample)"
    sess.cb.log(f"Pristine R = {_fmt_r(r_pr)}; short threshold {_fmt_r(thr)} ({basis})")
    if r_pr < thr:
        out["verdict"] = f"damaged/shorted before test (R {_fmt_r(r_pr)} < {_fmt_r(thr)})"
        return out

    f = run_forming(sess, polarity=p.polarity, v_start=p.form_v_start, v_step=p.form_v_step,
                    v_limit=p.form_v_limit, ilim=p.form_ilim, drop_factor=p.form_drop_factor,
                    initial_read=pr)
    out["v_form_V"] = f["v_form_V"]
    if not f["formed"]:
        out["verdict"] = f["verdict"]
        return out

    r = run_reset_search(sess, polarity=-p.polarity, v_start=p.reset_v_start,
                         v_step=p.reset_v_step, v_limit=p.reset_v_limit,
                         ilim=p.reset_ilim, rise_factor=p.reset_rise_factor)
    out["v_reset_V"] = r["v_reset_V"]
    if not r["reset_found"]:
        out["verdict"] = "formed at {:+.2f} V but {}".format(f["v_form_V"], r["verdict"])
        return out

    v_reset_mag = min(abs(r["v_reset_V"]) + p.reset_overdrive, p.reset_v_limit)
    c = run_cycling(sess, v_set=abs(f["v_form_V"]), ilim_set=p.set_ilim,
                    v_reset=v_reset_mag, ilim_reset=p.reset_ilim, n_cycles=p.n_cycles,
                    set_polarity=p.polarity, min_ratio=p.min_ratio,
                    max_consecutive_fail=max(3, p.n_cycles // 2),
                    stop_set_on_compliance=True)
    out.update({k: v for k, v in c.items() if k != "verdict"})
    out["v_form_V"] = f["v_form_V"]
    out["v_reset_V"] = c.get("v_reset_V") or r["v_reset_V"]
    out["verdict"] = c["verdict"]
    return out
