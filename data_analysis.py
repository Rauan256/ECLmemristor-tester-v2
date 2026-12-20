"""
data_analysis.py
================
Analysis helpers shared by the GUI and the protocols.

What changed in version 2
-------------------------
The old extractor took Ron from the branch right after Vset, where the current
is stuck at the compliance limit, so "Ron" was really V / I_compliance (the
setting, not the device). It is replaced by the four-read method:

    read 1: +Vread on the 0 → +Vmax branch      (state before SET)
    read 2: +Vread on the +Vmax → 0 branch      (state after SET)
    read 3: −Vread on the 0 → −Vmax branch      (still ON after 0 V?)
    read 4: −Vread on the −Vmax → 0 branch      (state after RESET)

    SET test     |I2| ≥ 3 |I1|        (+ sweep turned it ON)
    STORED test  |I3| ≥ 0.5 |I2|      (it stayed ON with no voltage)
    RESET test   |I4| ≤ |I3| / 3      (− sweep turned it OFF)

Points that sit at the current limit are never used for a resistance.

For the dedicated SET / READ / RESET / READ protocols, resistances come from
separate averaged reads (see protocols.py), which is the preferred method.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def in_compliance(currents, ilim, frac: float = 0.95) -> np.ndarray:
    """Boolean mask: point is at (or above) the current limit."""
    i = np.abs(np.asarray(currents, dtype=float))
    if ilim is None:
        return np.zeros_like(i, dtype=bool)
    lim = np.abs(np.asarray(ilim, dtype=float))
    return (i >= frac * lim) | (i > 9e37)


def safe_resistance(v: float, i: float, series_r: float = 0.0) -> Optional[float]:
    """|V/I| minus a series resistor, or None if undefined."""
    if i is None or v is None or not np.isfinite(i) or abs(i) < 1e-15:
        return None
    r = abs(v / i) - (series_r or 0.0)
    return float(r) if r > 0 else None


# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class CycleParameters:
    """Extracted parameters for a single bipolar I–V cycle."""
    cycle_index:  int
    timestamp:    str
    vset:         Optional[float] = None   # V  (HRS → LRS)
    vreset:       Optional[float] = None   # V  (LRS → HRS)
    ron:          Optional[float] = None   # Ω  = R(read 2)
    roff:         Optional[float] = None   # Ω  = R(read 1)
    on_off_ratio: Optional[float] = None   # roff / ron
    r_read1:      Optional[float] = None
    r_read2:      Optional[float] = None
    r_read3:      Optional[float] = None
    r_read4:      Optional[float] = None
    set_ok:       Optional[bool] = None
    stored_ok:    Optional[bool] = None
    reset_ok:     Optional[bool] = None
    switching:    Optional[bool] = None    # all three tests passed
    compliance_hit_pos: Optional[bool] = None
    compliance_hit_neg: Optional[bool] = None


# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class IVData:
    """Raw I–V data for a single cycle."""
    cycle_index: int
    timestamp:   str
    voltages:    List[float] = field(default_factory=list)
    currents:    List[float] = field(default_factory=list)
    ilims:       List[float] = field(default_factory=list)

    def add_point(self, v: float, i: float, ilim: Optional[float] = None):
        self.voltages.append(v)
        self.currents.append(i)
        self.ilims.append(np.nan if ilim is None else ilim)

    @property
    def v_arr(self) -> np.ndarray:
        return np.asarray(self.voltages, dtype=float)

    @property
    def i_arr(self) -> np.ndarray:
        return np.asarray(self.currents, dtype=float)

    @property
    def r_arr(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(self.i_arr) > 1e-15,
                            np.abs(self.v_arr / self.i_arr), np.nan)


# ═══════════════════════════════════════════════════════════════════════════════
def split_bipolar_branches(v: np.ndarray):
    """Index arrays for the 4 branches of 0 → +Vmax → 0 → −Vmax → 0."""
    n = len(v)
    if n < 4:
        return [np.array([], dtype=int)] * 4
    peak = int(np.argmax(v))
    after = np.where(v[peak:] <= 0)[0]
    zero = peak + int(after[0]) if len(after) else n - 1
    trough = int(np.argmin(v))
    if trough < zero:
        trough = zero
    return [np.arange(0, peak + 1), np.arange(peak, zero + 1),
            np.arange(zero, trough + 1), np.arange(trough, n)]


def read_on_branch(v, i, comp, idx, v_read, series_r=0.0):
    """
    Interpolated current at v_read on one monotonic branch, ignoring points
    in compliance. Returns (current, resistance) or (None, None).
    """
    if len(idx) < 2:
        return None, None
    vb, ib, cb = v[idx], i[idx], comp[idx]
    ok = ~cb
    vb, ib = vb[ok], ib[ok]
    if len(vb) < 2:
        return None, None
    order = np.argsort(vb)
    vb, ib = vb[order], ib[order]
    if not (vb[0] <= v_read <= vb[-1]):
        return None, None
    i_read = float(np.interp(v_read, vb, ib))
    return i_read, safe_resistance(v_read, i_read, series_r)


class ParameterExtractor:
    """
    Extracts switching parameters from a completed bipolar I–V cycle.

    • Vset / Vreset : first point at the current limit on the 0 → ±V branch,
                      or (if the limit is never reached) the first sustained
                      jump in log|I| by `jump_factor`.
    • Ron / Roff    : four-read method at ±v_read (default 0.5 V), never on
                      points that are in compliance.
    """

    def __init__(self, jump_factor: float = 2.0, v_threshold: float = 0.2,
                 v_read: float = 0.5, set_factor: float = 3.0,
                 stored_factor: float = 0.5, reset_factor: float = 3.0,
                 series_r: float = 0.0, r_percentile: float = 50.0):
        self.jump_factor = jump_factor
        self.v_threshold = v_threshold
        self.v_read = v_read
        self.set_factor = set_factor
        self.stored_factor = stored_factor
        self.reset_factor = reset_factor
        self.series_r = series_r
        self.r_percentile = r_percentile   # kept for compatibility

    def _detect_jump(self, voltages: np.ndarray, currents: np.ndarray) -> Optional[float]:
        abs_i = np.abs(currents)
        if len(abs_i) < 4:
            return None
        log_i = np.log10(np.where(abs_i > 1e-14, abs_i, 1e-14))
        log_smooth = np.convolve(log_i, np.ones(3) / 3, mode="same")
        dlog = np.diff(log_smooth)
        thr = np.log10(self.jump_factor)
        for k in range(1, len(dlog) - 1):
            if dlog[k] >= thr and dlog[k + 1] >= thr * 0.5:
                return float(voltages[k + 1])
        return None

    def _switch_voltage(self, v, i, comp, idx) -> Optional[float]:
        if len(idx) < 2:
            return None
        hits = idx[comp[idx]]
        if len(hits):
            return float(v[hits[0]])
        sel = idx[np.abs(v[idx]) >= self.v_threshold]
        if len(sel) >= 2:
            return self._detect_jump(v[sel], i[sel])
        return None

    def extract(self, iv: IVData, ilim=None) -> CycleParameters:
        """
        ilim: scalar compliance, or None to use the per-point ilims stored
        in iv (if any).
        """
        p = CycleParameters(cycle_index=iv.cycle_index, timestamp=iv.timestamp)
        v, i = iv.v_arr, iv.i_arr
        if len(v) < 4:
            return p
        if ilim is None and iv.ilims and np.isfinite(iv.ilims).any():
            ilim = np.asarray(iv.ilims, dtype=float)
        comp = in_compliance(i, ilim) if ilim is not None else np.zeros(len(v), bool)

        b1, b2, b3, b4 = split_bipolar_branches(v)
        p.compliance_hit_pos = bool(comp[b1].any() or comp[b2].any()) if len(b1) else None
        p.compliance_hit_neg = bool(comp[b3].any() or comp[b4].any()) if len(b3) else None
        p.vset = self._switch_voltage(v, i, comp, b1)
        p.vreset = self._switch_voltage(v, i, comp, b3)

        vr = abs(self.v_read)
        i1, p.r_read1 = read_on_branch(v, i, comp, b1, +vr, self.series_r)
        i2, p.r_read2 = read_on_branch(v, i, comp, b2, +vr, self.series_r)
        i3, p.r_read3 = read_on_branch(v, i, comp, b3, -vr, self.series_r)
        i4, p.r_read4 = read_on_branch(v, i, comp, b4, -vr, self.series_r)

        p.ron, p.roff = p.r_read2, p.r_read1
        if p.ron and p.roff:
            p.on_off_ratio = p.roff / p.ron
        if i1 is not None and i2 is not None:
            p.set_ok = abs(i2) >= self.set_factor * abs(i1)
        if i2 is not None and i3 is not None:
            p.stored_ok = abs(i3) >= self.stored_factor * abs(i2)
        if i3 is not None and i4 is not None:
            p.reset_ok = abs(i4) * self.reset_factor <= abs(i3)
        if None not in (p.set_ok, p.stored_ok, p.reset_ok):
            p.switching = bool(p.set_ok and p.stored_ok and p.reset_ok)
        logger.info(f"Cycle {iv.cycle_index}: Vset={p.vset}, Vreset={p.vreset}, "
                    f"R1..R4={p.r_read1},{p.r_read2},{p.r_read3},{p.r_read4}, "
                    f"switching={p.switching}")
        return p


def median_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.median(vals)) if vals else None
