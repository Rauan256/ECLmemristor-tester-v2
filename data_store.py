"""
data_store.py
=============
Saving runs so that SAMPLE, DEVICE, RUN and CYCLE are never confused.

Identity hierarchy
------------------
    sample  = one chip in a holder position, e.g. H3-S5
              (holder 1–5, position 1–9) with its stack, Hf:Zr ratio, anneal
    device  = one pad on that sample, e.g. P07
    run     = one press of START on that device (numbered R001, R002, … per
              device, counted from device_log.csv, so repeats on the same pad
              are never counted as new devices)
    cycle   = one SET/RESET (or one bipolar loop) inside a run
    step    = SET / RESET / READ / FORM / … inside a cycle

Folder layout
-------------
    data/
      device_log.csv                       one line per run (all samples)
      H3-S5_30-10-30_HZO1-1_550C/
        P07/
          run_info__<run_id>.csv           every setting + identity, once
          iv_data__<run_id>.csv            every measured point
          reads__<run_id>.csv              every dedicated read (averaged)
          parameters__<run_id>.csv         one line per cycle / forming step

    run_id example:
      H3-S5_30-10-30_HZO1-1_550C_P07_CYCLE_100uA_R003_20261207_143012
    Simulation runs start with SIM_ so they can never be mistaken for data.
"""

import csv
import os
import re
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

DEVICE_LOG_NAME = "device_log.csv"

DEVICE_LOG_FIELDS = [
    "logged_at", "run_id", "run_no", "simulation",
    "sample_id", "holder", "position", "stack", "hfzr_ratio", "anneal_C",
    "device_id", "pad_area_um2", "contact_method", "series_r_ohm",
    "mode", "status", "verdict",
    "r_pristine_ohm", "v_form_V", "v_set_V", "v_reset_V",
    "n_cycles_done", "n_cycles_pass", "r_on_median_ohm", "r_off_median_ohm",
    "ratio_median", "noise_floor_A", "notes", "folder",
]


def safe_component(value, max_len: int = 80) -> str:
    text = str(value if value is not None else "").strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"_+", "_", text).strip(" ._-")
    return text[:max_len]


def num_tag(value) -> str:
    try:
        text = f"{float(value):g}"
    except (TypeError, ValueError):
        text = str(value)
    return text.replace("-", "m").replace("+", "p").replace(".", "p")


def current_tag(value) -> str:
    try:
        current = abs(float(value))
    except (TypeError, ValueError):
        return safe_component(value, 16)
    if current >= 1.0:
        return f"{num_tag(current)}A"
    if current >= 1e-3:
        return f"{num_tag(round(current * 1e3, 6))}mA"
    if current >= 1e-6:
        return f"{num_tag(round(current * 1e6, 6))}uA"
    return f"{num_tag(round(current * 1e9, 6))}nA"


def sample_tag(ident: Dict) -> str:
    """H3-S5_30-10-30_HZO1-1_550C (parts left out when unknown)."""
    parts = [safe_component(ident.get("sample_id"), 20) or "sample"]
    stack = ident.get("stack")
    if stack:
        parts.append(safe_component(str(stack).replace("/", "-"), 20))
    ratio = ident.get("hfzr_ratio")
    if ratio:
        parts.append("HZO" + safe_component(str(ratio).replace(":", "-"), 10))
    anneal = ident.get("anneal_C")
    if anneal not in (None, ""):
        parts.append(f"{num_tag(anneal)}C")
    return "_".join(p for p in parts if p)


def _fmt(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, float):
        return "" if not np.isfinite(x) else f"{x:.8g}"
    return x


# ═══════════════════════════════════════════════════════════════════════════════
class DeviceLog:
    """data/device_log.csv: one line per run, used for run numbering and for
    the sample's typical pristine resistance."""

    def __init__(self, data_dir: str):
        self.path = os.path.join(data_dir, DEVICE_LOG_NAME)
        os.makedirs(data_dir, exist_ok=True)

    def rows(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def next_run_no(self, sample_id: str, device_id: str, simulation: bool = False) -> int:
        n = 0
        for r in self.rows():
            if (r.get("sample_id") == sample_id and r.get("device_id") == device_id
                    and r.get("simulation", "0") == ("1" if simulation else "0")):
                try:
                    n = max(n, int(r.get("run_no") or 0))
                except ValueError:
                    pass
        return n + 1

    def pristine_stats(self, sample_id: str, simulation: bool = False):
        """Median and count of first pristine reads on this sample (one per device)."""
        per_device = {}
        for r in self.rows():
            if r.get("sample_id") != sample_id or r.get("simulation", "0") != ("1" if simulation else "0"):
                continue
            val = r.get("r_pristine_ohm")
            dev = r.get("device_id")
            if val and dev not in per_device:
                try:
                    per_device[dev] = float(val)
                except ValueError:
                    pass
        vals = list(per_device.values())
        if not vals:
            return None, 0
        return float(np.median(vals)), len(vals)

    def append(self, row: Dict):
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=DEVICE_LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: _fmt(row.get(k)) for k in DEVICE_LOG_FIELDS})


# ═══════════════════════════════════════════════════════════════════════════════
class RunRecorder:
    """Writes all files of one run. Thread-safe enough for one worker thread."""

    POINT_FIELDS = [
        "sample_name", "run_id", "sample_id", "device_id", "run_no", "mode",
        "cycle_index", "step", "step_index", "point_index", "time_s", "timestamp",
        "voltage_V", "voltage_meas_V", "current_A", "ilim_A", "in_compliance",
    ]
    READ_FIELDS = [
        "run_id", "sample_id", "device_id", "run_no", "mode", "cycle_index",
        "label", "time_s", "timestamp", "v_read_V", "v_meas_V", "i_mean_A",
        "i_std_A", "n", "nplc", "r_ohm", "r_device_ohm", "above_noise",
        "in_compliance",
    ]

    def __init__(self, data_dir: str, ident: Dict, mode: str, settings: Dict,
                 simulation: bool, icc_for_name=None):
        self.data_dir = data_dir
        self.ident = dict(ident)
        self.mode = mode
        self.settings = dict(settings)
        self.simulation = bool(simulation)
        self.log = DeviceLog(data_dir)

        sid = self.ident.get("sample_id") or "sample"
        did = self.ident.get("device_id") or "device"
        self.run_no = self.log.next_run_no(sid, did, self.simulation)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stag = sample_tag(self.ident)
        parts = [stag, safe_component(did, 20), mode.upper()]
        if icc_for_name:
            parts.append(current_tag(icc_for_name))
        parts += [f"R{self.run_no:03d}", ts]
        self.run_id = ("SIM_" if self.simulation else "") + "_".join(parts)

        top = ("SIM_" if self.simulation else "") + stag
        self.folder = os.path.join(data_dir, top, safe_component(did, 20) or "device")
        os.makedirs(self.folder, exist_ok=True)
        self.iv_path = os.path.join(self.folder, f"iv_data__{self.run_id}.csv")
        self.reads_path = os.path.join(self.folder, f"reads__{self.run_id}.csv")
        self.param_path = os.path.join(self.folder, f"parameters__{self.run_id}.csv")
        self.metadata_path = os.path.join(self.folder, f"run_info__{self.run_id}.csv")

        self._t0 = datetime.now()
        self._pt_buf: List[Dict] = []
        self._param_fields: Optional[List[str]] = None
        self.n_points = 0
        self.n_reads = 0
        self.n_cycles = 0
        self.meta = {
            "run_id": self.run_id, "run_no": self.run_no, "mode": mode,
            "simulation_mode": self.simulation,
            **{k: v for k, v in self.ident.items()},
            **{f"set__{k}": v for k, v in self.settings.items()},
            "started_at": self._t0.isoformat(), "run_status": "running",
        }
        self._write_meta()

    # ── helpers ──────────────────────────────────────────────────────────────
    def elapsed(self) -> float:
        return (datetime.now() - self._t0).total_seconds()

    def _write_meta(self):
        with open(self.metadata_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["field", "value"])
            for k, v in self.meta.items():
                w.writerow([k, _fmt(v)])

    def _base(self):
        return {"run_id": self.run_id, "sample_id": self.ident.get("sample_id"),
                "device_id": self.ident.get("device_id"), "run_no": self.run_no,
                "mode": self.mode}

    # ── points ───────────────────────────────────────────────────────────────
    def add_point(self, *, cycle, step, step_index, v, v_meas, i, ilim, comp, t):
        row = {**self._base(), "sample_name": self.ident.get("sample_name"),
               "cycle_index": cycle, "step": step, "step_index": step_index,
               "point_index": self.n_points, "time_s": t,
               "timestamp": datetime.now().isoformat(timespec="milliseconds"),
               "voltage_V": v, "voltage_meas_V": v_meas, "current_A": i,
               "ilim_A": ilim, "in_compliance": comp}
        self._pt_buf.append(row)
        self.n_points += 1
        if len(self._pt_buf) >= 200:
            self.flush()

    def flush(self):
        if not self._pt_buf:
            return
        new = not os.path.exists(self.iv_path)
        with open(self.iv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.POINT_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            for r in self._pt_buf:
                w.writerow({k: _fmt(r.get(k)) for k in self.POINT_FIELDS})
        self._pt_buf.clear()

    # ── reads ────────────────────────────────────────────────────────────────
    def add_read(self, read: Dict):
        row = {**self._base(), **read}
        new = not os.path.exists(self.reads_path)
        with open(self.reads_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.READ_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: _fmt(row.get(k)) for k in self.READ_FIELDS})
        self.n_reads += 1

    # ── cycles / steps ───────────────────────────────────────────────────────
    def add_cycle(self, rec: Dict):
        self.flush()
        row = {"sample_name": self.ident.get("sample_name"), **self._base(), **rec}
        if self._param_fields is None:
            self._param_fields = list(row.keys())
        else:
            for k in row:
                if k not in self._param_fields:
                    self._param_fields.append(k)   # rare: new key later
        new = not os.path.exists(self.param_path)
        with open(self.param_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self._param_fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: _fmt(row.get(k)) for k in self._param_fields})
        self.n_cycles += 1
        self.meta["records_saved"] = self.n_cycles
        self._write_meta()

    # ── end of run ───────────────────────────────────────────────────────────
    def finalize(self, status: str, summary: Optional[Dict] = None,
                 error_message: Optional[str] = None):
        self.flush()
        summary = dict(summary or {})
        self.meta.update({f"result__{k}": v for k, v in summary.items()})
        self.meta["run_status"] = status
        self.meta["finished_at"] = datetime.now().isoformat()
        self.meta["points_saved"] = self.n_points
        self.meta["reads_saved"] = self.n_reads
        if error_message:
            self.meta["error_message"] = error_message
        self._write_meta()
        self.log.append({
            "logged_at": datetime.now().isoformat(timespec="seconds"),
            "run_id": self.run_id, "run_no": self.run_no,
            "simulation": 1 if self.simulation else 0,
            **self.ident, "mode": self.mode, "status": status,
            "noise_floor_A": self.settings.get("noise_floor_A"),
            "notes": self.ident.get("notes"), "folder": self.folder,
            **summary,
        })
