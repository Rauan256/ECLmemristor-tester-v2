"""
gui.py
======
PyQt5 + pyqtgraph GUI for the Keithley 2450 Memristor Tester (version 2).

Connecting is unchanged: type the VISA resource, untick Simulation mode and
press Connect (or leave Simulation ticked to try everything offline).

New in version 2
----------------
• Sample / device identity: holder, position, stack, Hf:Zr ratio, anneal,
  pad ID, pad area, contact method, series resistor. Runs are numbered per
  device (R001, R002, …) and every run is logged in data/device_log.csv.
• Measurement modes: screening, noise floor, read, forming search, RESET
  search, SET/RESET cycling, retention, and the classic loop.
• Separate current limits for SET and RESET, separate NPLC for reads.
• Dedicated averaged reads at a small voltage (default 0.2 V) give R_ON/R_OFF;
  no resistance is ever taken from points that sit at the current limit.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
import pyqtgraph.exporters
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QTabWidget,
    QTextEdit, QVBoxLayout, QWidget,
)

from keithley_controller import Keithley2450, SimulatedKeithley
from data_store import DeviceLog, RunRecorder
from protocols import (Callbacks, CommonSettings, MeasurementSession, ScreeningSettings,
                       StopRequested, run_classic, run_cycling, run_forming, run_noise,
                       run_read, run_reset_search, run_retention, run_screening)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_SCRIPT_DIR, "data")

# ── colour palette ─────────────────────────────────────────────────────────────
BG, BG2, BG3 = "#0d1117", "#161b22", "#21262d"
ACCENT, GREEN, RED, YELLOW = "#58a6ff", "#3fb950", "#f85149", "#d29922"
TEXT, TEXT_DIM, BORDER = "#c9d1d9", "#8b949e", "#30363d"
PLOT_COLORS = ["#58a6ff", "#3fb950", "#d29922", "#f78166",
               "#bc8cff", "#39d353", "#ff7b72", "#ffa657"]
STEP_COLORS = {"SET": GREEN, "FORM": "#bc8cff", "RESET": RED,
               "LOOP+": ACCENT, "LOOP-": "#f78166"}
MAX_ARCHIVED_TRACES = 12

MODES = [
    ("screen",    "Screening: pristine → form → reset → cycles"),
    ("noise",     "Noise floor (probe lifted)"),
    ("read",      "Read only (pristine / read-disturb)"),
    ("forming",   "Forming search (step up, stop at jump)"),
    ("reset",     "RESET search (step down, high limit)"),
    ("cycling",   "SET / RESET cycling (endurance)"),
    ("retention", "Retention"),
    ("classic",   "Classic bipolar loop (old mode)"),
]


# ═══════════════════════════════════════════════════════════════════════════════
def dspin(mn, mx, val, dec, suffix="", step=None, tip=None):
    s = QDoubleSpinBox()
    s.setRange(mn, mx)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    if step:
        s.setSingleStep(step)
    if tip:
        s.setToolTip(tip)
    return s


def ispin(mn, mx, val, tip=None):
    s = QSpinBox()
    s.setRange(mn, mx)
    s.setValue(val)
    if tip:
        s.setToolTip(tip)
    return s


def uA(spin) -> float:
    """Spin boxes for currents are in µA; protocols use A."""
    return spin.value() * 1e-6


def fmt_r(r) -> str:
    if r is None or not np.isfinite(r):
        return "-"
    for unit, scale in (("GΩ", 1e9), ("MΩ", 1e6), ("kΩ", 1e3)):
        if abs(r) >= scale:
            return f"{r / scale:.3g} {unit}"
    return f"{r:.3g} Ω"


class StyledGroupBox(QGroupBox):
    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self.setStyleSheet(f"""
            QGroupBox {{ color: {ACCENT}; border: 1px solid {BORDER}; border-radius: 6px;
                         margin-top: 8px; font-weight: bold; font-size: 11px; }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
        """)


# ═══════════════════════════════════════════════════════════════════════════════
class ProtocolWorker(QThread):
    point_ready = pyqtSignal(float, float, str, int)
    read_ready = pyqtSignal(object)
    record_ready = pyqtSignal(object)
    log_msg = pyqtSignal(str)
    status_msg = pyqtSignal(str)
    finished_run = pyqtSignal(str, object)       # status, summary
    error = pyqtSignal(str)

    def __init__(self, instrument, mode: str, common: CommonSettings, params: Dict,
                 ident: Dict, simulation: bool, icc_for_name=None, extra=None):
        super().__init__()
        self.instrument = instrument
        self.mode = mode
        self.common = common
        self.params = params
        self.ident = ident
        self.simulation = simulation
        self.icc_for_name = icc_for_name
        self.extra = extra or {}
        self._stop = False
        self.recorder: Optional[RunRecorder] = None

    def request_stop(self):
        self._stop = True

    def run(self):
        worker = self

        class QtCB(Callbacks):
            def point(self, v, i, step, cycle): worker.point_ready.emit(v, i, step, cycle)
            def read(self, read): worker.read_ready.emit(read)
            def record(self, rec): worker.record_ready.emit(rec)
            def log(self, msg): worker.log_msg.emit(msg)
            def status(self, msg): worker.status_msg.emit(msg)

        settings = {"mode_params": self.params, **self.common.as_dict()}
        settings["noise_floor_A"] = self.common.noise_floor
        try:
            self.recorder = RunRecorder(DATA_DIR, self.ident, self.mode, settings,
                                        self.simulation, self.icc_for_name)
        except Exception as exc:                       # noqa: BLE001
            self.error.emit(f"Could not create data files: {exc}")
            return
        self.log_msg.emit(f"Run ID: {self.recorder.run_id}")
        sess = MeasurementSession(self.instrument, self.common, self.recorder, QtCB(),
                                  should_stop=lambda: self._stop)
        status, summary, err = "completed", {}, None
        try:
            sess.begin(self.common.ilim_read)
            summary = self._dispatch(sess)
        except StopRequested:
            status, summary = "stopped", {"verdict": "stopped by user"}
        except Exception as exc:                       # noqa: BLE001
            logger.exception("Protocol error")
            status, err = "error", str(exc)
            summary = {"verdict": f"error: {exc}"}
        finally:
            sess.end()
        try:
            self.recorder.finalize(status, summary, err)
        except Exception as exc:                       # noqa: BLE001
            self.log_msg.emit(f"Could not finalize files: {exc}")
        if status == "error":
            self.error.emit(err)
        self.finished_run.emit(status, summary)

    def _dispatch(self, sess):
        p = self.params
        m = self.mode
        if m == "noise":
            return run_noise(sess, n_points=p["n_points"])
        if m == "read":
            return run_read(sess, repeats=p["repeats"], interval=p["interval"],
                            pristine=p["pristine"])
        if m == "forming":
            return run_forming(sess, polarity=p["polarity"], v_start=p["v_start"],
                               v_step=p["v_step"], v_limit=p["v_limit"], ilim=p["ilim"],
                               drop_factor=p["drop_factor"],
                               stop_on_jump=p["jump_factor"] or None)
        if m == "reset":
            return run_reset_search(sess, polarity=p["polarity"], v_start=p["v_start"],
                                    v_step=p["v_step"], v_limit=p["v_limit"],
                                    ilim=p["ilim"], rise_factor=p["rise_factor"])
        if m == "cycling":
            return run_cycling(sess, v_set=p["v_set"], ilim_set=p["ilim_set"],
                               v_reset=p["v_reset"], ilim_reset=p["ilim_reset"],
                               n_cycles=p["n_cycles"], set_polarity=p["polarity"],
                               min_ratio=p["min_ratio"],
                               max_consecutive_fail=p["max_fail"],
                               stop_set_on_compliance=p["stop_set"])
        if m == "retention":
            return run_retention(sess, interval=p["interval"], duration=p["duration"],
                                 log_spacing=p["log_spacing"],
                                 output_off_between=p["output_off"])
        if m == "classic":
            return run_classic(sess, vmax=p["vmax"], ilim=p["ilim"],
                               ilim_neg=p["ilim_neg"], n_cycles=p["n_cycles"],
                               v_analysis=p["v_analysis"])
        if m == "screen":
            return run_screening(sess, ScreeningSettings(**p),
                                 sample_pristine_median=self.extra.get("pristine_median"),
                                 n_known=self.extra.get("pristine_n", 0))
        raise ValueError(f"Unknown mode {m}")


# ═══════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Memristor Tester  ·  Keithley 2450  ·  v2")
        self.resize(1480, 900)
        self._instrument = None
        self._worker: Optional[ProtocolWorker] = None
        self._run_mode = None
        self._reset_buffers()
        self._apply_theme()
        self._build_ui()
        self._update_identity_info()
        self._redraw_timer = QTimer(self)
        self._redraw_timer.timeout.connect(self._refresh_live)
        self._redraw_timer.start(100)

    def _reset_buffers(self):
        self._v_buf: List[float] = []
        self._i_buf: List[float] = []
        self._trace_key = None
        self._noise_buf: List[float] = []
        self._cyc: List[int] = []
        self._ron: List[float] = []
        self._roff: List[float] = []
        self._ratio: List[float] = []
        self._vset: List[float] = []
        self._vreset: List[float] = []
        self._read_t: List[float] = []
        self._read_r: List[float] = []
        self._step_v: List[float] = []
        self._step_r: List[float] = []
        self._pass_count = 0
        self._dirty = False

    # ── theme ────────────────────────────────────────────────────────────────
    def _apply_theme(self):
        pg.setConfigOption("background", BG)
        pg.setConfigOption("foreground", TEXT)
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: {BG}; color: {TEXT};
                font-family: Consolas, monospace; font-size: 12px; }}
            QLabel {{ color: {TEXT}; }}
            QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ background: {BG3};
                border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 5px; color: {TEXT}; }}
            QPushButton {{ background: {BG3}; border: 1px solid {BORDER}; border-radius: 4px;
                padding: 6px 14px; color: {TEXT}; }}
            QPushButton:hover {{ background: {BG2}; border-color: {ACCENT}; }}
            QPushButton#start_btn {{ background: #1f6feb; border-color: #388bfd; color: white;
                font-weight: bold; }}
            QPushButton#stop_btn {{ background: #b91c1c; border-color: #ef4444; color: white;
                font-weight: bold; }}
            QTextEdit {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: 4px;
                color: {TEXT_DIM}; font-size: 11px; }}
            QTabWidget::pane {{ border: 1px solid {BORDER}; background: {BG}; }}
            QTabBar::tab {{ background: {BG3}; border: 1px solid {BORDER}; padding: 6px 14px;
                color: {TEXT_DIM}; }}
            QTabBar::tab:selected {{ background: {BG}; color: {ACCENT}; }}
            QCheckBox {{ color: {TEXT}; }}
            QScrollArea {{ border: none; }}
        """)

    # ── layout ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QHBoxLayout(central)
        main_lay.setContentsMargins(8, 8, 8, 8)
        splitter = QSplitter(Qt.Horizontal)
        main_lay.addWidget(splitter)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setSpacing(8)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.addWidget(self._build_connection_group())
        left_lay.addWidget(self._build_sample_group())
        left_lay.addWidget(self._build_mode_group())
        left_lay.addWidget(self._build_common_group())
        left_lay.addStretch()
        left.setFixedWidth(372)
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(392)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        mid = QWidget()
        mid.setFixedWidth(270)
        mid_lay = QVBoxLayout(mid)
        mid_lay.setContentsMargins(0, 0, 0, 0)
        mid_lay.addWidget(self._build_control_group())
        mid_lay.addWidget(self._build_status_group())
        mid_lay.addWidget(self._build_export_group())
        mid_lay.addStretch()

        right = QTabWidget()
        right.addTab(self._build_iv_tab(), "I-V Curve")
        right.addTab(self._build_cycles_tab(), "R_ON / R_OFF vs cycle")
        right.addTab(self._build_vswitch_tab(), "Vset / Vreset")
        right.addTab(self._build_steps_tab(), "Form / RESET steps")
        right.addTab(self._build_reads_tab(), "Reads / Retention / Noise")
        right.addTab(self._build_log_tab(), "Log")
        self._tabs = right

        splitter.addWidget(scroll)
        splitter.addWidget(mid)
        splitter.addWidget(right)
        splitter.setStretchFactor(2, 1)

    # ── Instrument (unchanged connection flow) ───────────────────────────────
    def _build_connection_group(self):
        grp = StyledGroupBox("Instrument")
        lay = QGridLayout(grp)
        lay.addWidget(QLabel("VISA Resource:"), 0, 0)
        self.visa_edit = QLineEdit("TCPIP0::10.1.198.37::inst0::INSTR")
        lay.addWidget(self.visa_edit, 0, 1)
        self.sim_check = QCheckBox("Simulation mode")
        self.sim_check.setChecked(True)
        self.sim_check.setToolTip("Simulated runs are saved with a SIM_ prefix and never "
                                  "mix with real data.")
        self.sim_check.toggled.connect(self._update_identity_info)
        lay.addWidget(self.sim_check, 1, 0, 1, 2)
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self._on_connect)
        lay.addWidget(self.connect_btn, 2, 0, 1, 2)
        return grp

    # ── Sample & device identity ─────────────────────────────────────────────
    def _build_sample_group(self):
        grp = StyledGroupBox("Sample && device")
        lay = QGridLayout(grp)
        lay.setSpacing(5)
        r = 0
        self.holder_spin = ispin(1, 99, 1, "Sample holder number (you have 5)")
        self.position_spin = ispin(1, 99, 1, "Position of the sample in the holder (1–9)")
        lay.addWidget(QLabel("Holder / position:"), r, 0)
        hp = QHBoxLayout()
        hp.addWidget(self.holder_spin)
        hp.addWidget(self.position_spin)
        lay.addLayout(hp, r, 1); r += 1
        self.sample_id_label = QLabel("Sample ID: H1-S1")
        self.sample_id_label.setStyleSheet(f"color: {ACCENT};")
        lay.addWidget(self.sample_id_label, r, 0, 1, 2); r += 1

        def combo(items, editable=True, tip=None):
            c = QComboBox()
            c.setEditable(editable)
            c.addItems(items)
            if tip:
                c.setToolTip(tip)
            return c

        self.stack_combo = combo(["30/10/30", "10/10/10"], tip="TiN / HZO / TiN thicknesses, nm")
        self.ratio_combo = combo(["1:1", "2:1", "1:2"], tip="Hf:Zr ratio of the HZO layer")
        self.anneal_combo = combo(["550", "600", "650", ""],
                                  tip="RTA temperature in °C (blank = not annealed / unknown)")
        self.device_edit = QLineEdit()
        self.device_edit.setPlaceholderText("required, e.g. P07")
        self.device_edit.setToolTip("Pad / device ID on this sample. Use the same ID every "
                                    "time you return to the same pad.")
        self.area_edit = QLineEdit()
        self.area_edit.setPlaceholderText("optional, µm²")
        self.contact_combo = combo(["pad-to-pad", "paste-to-pad (paste on HZO)",
                                    "scratched bottom contact", "edge contact"],
                                   tip="How the bottom electrode is contacted")
        self.series_r_spin = dspin(0, 1e7, 0, 0, " Ω", 1000,
                                   "External series resistor at the probe (subtracted from R)")
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("e.g. top-left cell, probe 2 re-landed")
        for label, w in [("Stack (nm):", self.stack_combo), ("Hf:Zr ratio:", self.ratio_combo),
                         ("Anneal (°C):", self.anneal_combo), ("Device / pad ID:", self.device_edit),
                         ("Pad area:", self.area_edit), ("Bottom contact:", self.contact_combo),
                         ("Series resistor:", self.series_r_spin), ("Notes:", self.notes_edit)]:
            lay.addWidget(QLabel(label), r, 0)
            lay.addWidget(w, r, 1); r += 1
        self.ident_info = QLabel("")
        self.ident_info.setWordWrap(True)
        self.ident_info.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px;")
        lay.addWidget(self.ident_info, r, 0, 1, 2)

        for w in (self.holder_spin, self.position_spin):
            w.valueChanged.connect(self._update_identity_info)
        self.device_edit.textChanged.connect(self._update_identity_info)
        self._ident_widgets = [self.holder_spin, self.position_spin, self.stack_combo,
                               self.ratio_combo, self.anneal_combo, self.device_edit,
                               self.area_edit, self.contact_combo, self.series_r_spin,
                               self.notes_edit]
        return grp

    def _sample_id(self) -> str:
        return f"H{self.holder_spin.value()}-S{self.position_spin.value()}"

    def _update_identity_info(self, *_):
        sid = self._sample_id()
        self.sample_id_label.setText(f"Sample ID: {sid}")
        sim = self.sim_check.isChecked()
        log = DeviceLog(DATA_DIR)
        try:
            med, n = log.pristine_stats(sid, sim)
            dev = self.device_edit.text().strip()
            nxt = log.next_run_no(sid, dev, sim) if dev else None
        except Exception:                               # noqa: BLE001
            med, n, nxt = None, 0, None
        parts = []
        if nxt:
            parts.append(f"Next run on this pad: R{nxt:03d}"
                         + (" (pad already measured before)" if nxt > 1 else " (new pad)"))
        parts.append(f"Sample pristine median: {fmt_r(med)} from {n} pad(s)" if n
                     else "No pristine reads on this sample yet")
        if sim:
            parts.append("SIMULATION: files get the SIM_ prefix")
        self.ident_info.setText("\n".join(parts))
        self._pristine_median, self._pristine_n = med, n

    # ── Mode selector and per-mode parameters ────────────────────────────────
    def _build_mode_group(self):
        grp = StyledGroupBox("Measurement mode")
        lay = QVBoxLayout(grp)
        self.mode_combo = QComboBox()
        for _, label in MODES:
            self.mode_combo.addItem(label)
        lay.addWidget(self.mode_combo)
        self.mode_help = QLabel("")
        self.mode_help.setWordWrap(True)
        self.mode_help.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px;")
        lay.addWidget(self.mode_help)
        self.mode_stack = QStackedWidget()
        self._mode_widgets: Dict[str, Dict] = {}
        builders = {"screen": self._page_screen, "noise": self._page_noise,
                    "read": self._page_read, "forming": self._page_forming,
                    "reset": self._page_reset, "cycling": self._page_cycling,
                    "retention": self._page_retention, "classic": self._page_classic}
        for key, _ in MODES:
            page, widgets, help_text = builders[key]()
            self._mode_widgets[key] = {"w": widgets, "help": help_text}
            self.mode_stack.addWidget(page)
        lay.addWidget(self.mode_stack)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._on_mode_changed(0)
        return grp

    def _on_mode_changed(self, idx):
        self.mode_stack.setCurrentIndex(idx)
        for k in range(self.mode_stack.count()):
            pol = QSizePolicy.Preferred if k == idx else QSizePolicy.Ignored
            self.mode_stack.widget(k).setSizePolicy(QSizePolicy.Preferred, pol)
        self.mode_stack.adjustSize()
        key = MODES[idx][0]
        self.mode_help.setText(self._mode_widgets[key]["help"])

    @staticmethod
    def _page(rows):
        page = QWidget()
        lay = QGridLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(5)
        widgets = {}
        for r, (key, label, w) in enumerate(rows):
            if isinstance(w, QCheckBox):
                lay.addWidget(w, r, 0, 1, 2)
            else:
                lbl = QLabel(label)
                lbl.setWordWrap(True)
                lay.addWidget(lbl, r, 0)
                lay.addWidget(w, r, 1)
            widgets[key] = w
        lay.setColumnStretch(0, 3)
        lay.setColumnStretch(1, 2)
        lay.setRowStretch(len(rows), 1)
        return page, widgets

    @staticmethod
    def _polarity_combo(default_positive=True):
        c = QComboBox()
        c.addItems(["positive (+)", "negative (−)"])
        c.setCurrentIndex(0 if default_positive else 1)
        return c

    def _page_screen(self):
        rows = [
            ("polarity", "SET/forming polarity:", self._polarity_combo(True)),
            ("form_v_start", "Form V start:", dspin(0.1, 20, 1.5, 2, " V", 0.1)),
            ("form_v_step", "Form V step:", dspin(0.01, 2, 0.2, 2, " V", 0.05)),
            ("form_v_limit", "Form V max:", dspin(0.1, 20, 5.0, 2, " V", 0.1)),
            ("form_ilim", "Forming limit:", dspin(0.001, 1e5, 10, 3, " µA", 1)),
            ("form_drop_factor", "Formed if R drops ×:", dspin(1.5, 1e6, 10, 1, "", 1)),
            ("reset_v_start", "RESET |V| start:", dspin(0.05, 20, 0.5, 2, " V", 0.1)),
            ("reset_v_step", "RESET |V| step:", dspin(0.01, 2, 0.2, 2, " V", 0.05)),
            ("reset_v_limit", "RESET |V| max:", dspin(0.1, 20, 2.5, 2, " V", 0.1)),
            ("reset_ilim", "RESET limit:", dspin(1, 1e5, 1000, 1, " µA", 100)),
            ("reset_rise_factor", "Reset if R rises ×:", dspin(1.5, 1e6, 5, 1, "", 1)),
            ("set_ilim", "SET limit (cycles):", dspin(0.001, 1e5, 100, 3, " µA", 10)),
            ("reset_overdrive", "RESET overdrive:", dspin(0, 2, 0.2, 2, " V", 0.05)),
            ("n_cycles", "Cycles:", ispin(1, 10000, 10)),
            ("min_ratio", "Pass if R_OFF/R_ON ≥:", dspin(1.1, 1e6, 3, 1, "", 0.5)),
            ("short_factor", "Shorted if R < median ÷:", dspin(2, 1e9, 100, 0, "", 10)),
            ("short_abs_ohm", "…or (first 3 pads) R <:", dspin(1, 1e12, 1e4, 0, " Ω", 1000)),
        ]
        page, w = self._page(rows)
        help_text = ("One button per pad. Pristine read → positive-only forming sweeps that stop "
                     "at the first jump → negative RESET search with a high limit → short "
                     "SET/RESET cycling with reads. Gives one verdict per pad in device_log.csv.")
        return page, w, help_text

    def _page_noise(self):
        page, w = self._page([("n_points", "Points:", ispin(10, 100000, 200))])
        return page, w, ("LIFT the probe off the pad. Measures the current at 0 V with the read "
                         "NPLC. The result fills 'Noise floor' below; reads must be 10× above it.")

    def _page_read(self):
        page, w = self._page([
            ("repeats", "Number of reads:", ispin(1, 100000, 1)),
            ("interval", "Interval between reads:", dspin(0, 1e5, 0, 2, " s", 1)),
            ("pristine", "", QCheckBox("This is the pristine (fresh pad) read")),
        ])
        w["pristine"].setChecked(False)
        return page, w, ("Holds V_read and averages N points per read. Tick 'pristine' for a "
                         "fresh pad (it sets the sample's normal starting R). 100 reads on an ON "
                         "and an OFF device is the read-disturb check.")

    def _page_forming(self):
        page, w = self._page([
            ("polarity", "Polarity:", self._polarity_combo(True)),
            ("v_start", "V start:", dspin(0.05, 20, 1.5, 2, " V", 0.1)),
            ("v_step", "V step:", dspin(0.01, 2, 0.2, 2, " V", 0.05)),
            ("v_limit", "V max:", dspin(0.1, 20, 5.0, 2, " V", 0.1)),
            ("ilim", "Current limit:", dspin(0.001, 1e5, 10, 3, " µA", 1)),
            ("drop_factor", "Stop when R drops ×:", dspin(1.5, 1e6, 10, 1, "", 1)),
            ("jump_factor", "Stop sweep if I jumps × (0=off):", dspin(0, 1e4, 10, 1, "", 1)),
        ])
        return page, w, ("Sweeps 0 → V → 0 (one polarity), reads after each, raises V by the "
                         "step. A sweep stops the moment the current hits the limit or jumps, so "
                         "the new filament is not overgrown. Stops when R drops by the factor.")

    def _page_reset(self):
        page, w = self._page([
            ("polarity", "Polarity:", self._polarity_combo(False)),
            ("v_start", "|V| start:", dspin(0.05, 20, 0.5, 2, " V", 0.1)),
            ("v_step", "|V| step:", dspin(0.01, 2, 0.2, 2, " V", 0.05)),
            ("v_limit", "|V| max:", dspin(0.1, 20, 2.5, 2, " V", 0.1)),
            ("ilim", "Current limit:", dspin(1, 1e5, 1000, 1, " µA", 100)),
            ("rise_factor", "Stop when R rises ×:", dspin(1.5, 1e6, 5, 1, "", 1)),
        ])
        return page, w, ("After forming/SET: sweeps 0 → −V → 0 with a HIGH limit (RESET needs "
                         "more current than SET), reads after each, steps |V| up until R rises "
                         "by the factor.")

    def _page_cycling(self):
        stop_set = QCheckBox("Stop SET sweep when the limit is reached")
        stop_set.setChecked(True)
        page, w = self._page([
            ("polarity", "SET polarity:", self._polarity_combo(True)),
            ("v_set", "SET |V| max:", dspin(0.05, 20, 1.5, 2, " V", 0.1)),
            ("ilim_set", "SET limit:", dspin(0.001, 1e5, 100, 3, " µA", 10)),
            ("v_reset", "RESET |V| max:", dspin(0.05, 20, 1.5, 2, " V", 0.1)),
            ("ilim_reset", "RESET limit:", dspin(1, 1e5, 1000, 1, " µA", 100)),
            ("n_cycles", "Cycles:", ispin(1, 1000000, 50)),
            ("min_ratio", "Pass if ratio ≥:", dspin(1.1, 1e6, 3, 1, "", 0.5)),
            ("max_fail", "Stop after N fails in a row (0=never):", ispin(0, 100000, 5)),
            ("stop_set", "", stop_set),
        ])
        return page, w, ("SET sweep → READ → RESET sweep → READ, repeated. Each step has its own "
                         "limit. R_ON and R_OFF come only from the reads. Use the V_SET / V_RESET "
                         "found by forming and RESET search.")

    def _page_retention(self):
        log_sp = QCheckBox("Log-spaced read times")
        log_sp.setChecked(True)
        page, w = self._page([
            ("interval", "First interval:", dspin(0.1, 1e6, 10, 1, " s", 1)),
            ("duration", "Total time:", dspin(1, 1e7, 3600, 0, " s", 60)),
            ("log_spacing", "", log_sp),
            ("output_off", "", QCheckBox("Output OFF between reads (else hold 0 V)")),
        ])
        return page, w, ("Put the pad in ON or OFF first (cycling / SET / RESET), then run this. "
                         "Reads the state at fixed or log-spaced times and reports the drift.")

    def _page_classic(self):
        sep = QCheckBox("Separate limit for the negative half")
        sep.setChecked(False)
        page, w = self._page([
            ("vmax", "Vmax:", dspin(0.1, 20, 3.0, 2, " V", 0.1)),
            ("ilim", "Compliance:", dspin(0.001, 1e5, 1000, 3, " µA", 10)),
            ("separate", "", sep),
            ("ilim_neg", "Negative-half limit:", dspin(0.001, 1e5, 1000, 3, " µA", 100)),
            ("n_cycles", "Cycles (N):", ispin(1, 100000, 10)),
            ("v_analysis", "Analysis read V:", dspin(0.05, 5, 0.5, 2, " V", 0.1)),
        ])
        return page, w, ("The old 0 → +V → 0 → −V → 0 loop, for comparison with earlier data. "
                         "Ron/Roff now come from the four-read test at ±V_analysis, never from "
                         "points at the limit. Prefer the cycling mode for new measurements.")

    def _mode_params(self, key) -> Dict:
        w = self._mode_widgets[key]["w"]

        def pol(c):
            return +1 if c.currentIndex() == 0 else -1

        if key == "screen":
            return {"polarity": pol(w["polarity"]),
                    "form_v_start": w["form_v_start"].value(),
                    "form_v_step": w["form_v_step"].value(),
                    "form_v_limit": w["form_v_limit"].value(),
                    "form_ilim": uA(w["form_ilim"]),
                    "form_drop_factor": w["form_drop_factor"].value(),
                    "reset_v_start": w["reset_v_start"].value(),
                    "reset_v_step": w["reset_v_step"].value(),
                    "reset_v_limit": w["reset_v_limit"].value(),
                    "reset_ilim": uA(w["reset_ilim"]),
                    "reset_rise_factor": w["reset_rise_factor"].value(),
                    "set_ilim": uA(w["set_ilim"]),
                    "reset_overdrive": w["reset_overdrive"].value(),
                    "n_cycles": w["n_cycles"].value(),
                    "min_ratio": w["min_ratio"].value(),
                    "short_factor": w["short_factor"].value(),
                    "short_abs_ohm": w["short_abs_ohm"].value()}
        if key == "noise":
            return {"n_points": w["n_points"].value()}
        if key == "read":
            return {"repeats": w["repeats"].value(), "interval": w["interval"].value(),
                    "pristine": w["pristine"].isChecked()}
        if key == "forming":
            return {"polarity": pol(w["polarity"]), "v_start": w["v_start"].value(),
                    "v_step": w["v_step"].value(), "v_limit": w["v_limit"].value(),
                    "ilim": uA(w["ilim"]), "drop_factor": w["drop_factor"].value(),
                    "jump_factor": w["jump_factor"].value()}
        if key == "reset":
            return {"polarity": pol(w["polarity"]), "v_start": w["v_start"].value(),
                    "v_step": w["v_step"].value(), "v_limit": w["v_limit"].value(),
                    "ilim": uA(w["ilim"]), "rise_factor": w["rise_factor"].value()}
        if key == "cycling":
            return {"polarity": pol(w["polarity"]), "v_set": w["v_set"].value(),
                    "ilim_set": uA(w["ilim_set"]), "v_reset": w["v_reset"].value(),
                    "ilim_reset": uA(w["ilim_reset"]), "n_cycles": w["n_cycles"].value(),
                    "min_ratio": w["min_ratio"].value(), "max_fail": w["max_fail"].value(),
                    "stop_set": w["stop_set"].isChecked()}
        if key == "retention":
            return {"interval": w["interval"].value(), "duration": w["duration"].value(),
                    "log_spacing": w["log_spacing"].isChecked(),
                    "output_off": w["output_off"].isChecked()}
        if key == "classic":
            return {"vmax": w["vmax"].value(), "ilim": uA(w["ilim"]),
                    "ilim_neg": uA(w["ilim_neg"]) if w["separate"].isChecked() else None,
                    "n_cycles": w["n_cycles"].value(), "v_analysis": w["v_analysis"].value()}
        return {}

    @staticmethod
    def _icc_for_name(key, p):
        return {"screen": p.get("form_ilim"), "forming": p.get("ilim"),
                "reset": p.get("ilim"), "cycling": p.get("ilim_set"),
                "classic": p.get("ilim")}.get(key)

    # ── Common read / sweep settings ─────────────────────────────────────────
    def _build_common_group(self):
        grp = StyledGroupBox("Read && sweep settings (all modes)")
        lay = QGridLayout(grp)
        lay.setSpacing(5)
        self.vread_spin = dspin(0.01, 2, 0.2, 3, " V", 0.05,
                                "Read voltage: small enough not to move ions")
        self.nread_spin = ispin(1, 1000, 10, "Points averaged per read")
        self.nplc_read_spin = dspin(0.01, 10, 1.0, 2, "", 0.5,
                                    "NPLC 1 averages one full 50 Hz mains cycle: removes hum")
        self.ilim_read_spin = dspin(0.001, 1e5, 1000, 3, " µA", 100, "Current limit during reads (keep above the ON-state read current)")
        self.settle_spin = dspin(0, 10, 0.05, 3, " s", 0.01, "Wait before a read starts")
        self.step_spin = dspin(0.001, 1.0, 0.02, 3, " V", 0.005)
        self.delay_spin = dspin(0.0, 5.0, 0.01, 3, " s", 0.005)
        self.nplc_sweep_spin = dspin(0.01, 10, 0.1, 2, "", 0.1)
        self.noise_spin = QLineEdit("0")
        self.noise_spin.setToolTip("Noise std in A. Filled automatically by the Noise floor "
                                   "mode. 0 = unknown.")
        self.noise_factor_spin = dspin(1, 1000, 10, 1, "×", 1)
        self.fixed_range_check = QCheckBox("Fix current range to the limit during sweeps")
        self.fixed_range_check.setToolTip("Can make the limit react faster at SET "
                                          "(less overshoot). Reads always use auto range.")
        rows = [("Read voltage:", self.vread_spin), ("Points per read:", self.nread_spin),
                ("Read NPLC:", self.nplc_read_spin), ("Read limit:", self.ilim_read_spin),
                ("Read settle:", self.settle_spin), ("Sweep step:", self.step_spin),
                ("Sweep delay:", self.delay_spin), ("Sweep NPLC:", self.nplc_sweep_spin),
                ("Noise floor (A):", self.noise_spin), ("Trust reads above:", self.noise_factor_spin)]
        for r, (label, w) in enumerate(rows):
            lay.addWidget(QLabel(label), r, 0)
            lay.addWidget(w, r, 1)
        lay.addWidget(self.fixed_range_check, len(rows), 0, 1, 2)
        return grp

    def _common_settings(self) -> CommonSettings:
        try:
            nf = float(self.noise_spin.text().strip() or 0)
        except ValueError:
            nf = 0.0
        return CommonSettings(
            sweep_step=self.step_spin.value(), delay=self.delay_spin.value(),
            nplc_sweep=self.nplc_sweep_spin.value(), v_read=self.vread_spin.value(),
            n_read=self.nread_spin.value(), nplc_read=self.nplc_read_spin.value(),
            ilim_read=uA(self.ilim_read_spin), settle_read=self.settle_spin.value(),
            series_r=self.series_r_spin.value(), noise_floor=max(nf, 0.0),
            noise_factor=self.noise_factor_spin.value(),
            fixed_range_sweeps=self.fixed_range_check.isChecked())

    # ── control / status / export ────────────────────────────────────────────
    def _build_control_group(self):
        grp = StyledGroupBox("Control")
        lay = QHBoxLayout(grp)
        self.start_btn = QPushButton("▶  START")
        self.start_btn.setObjectName("start_btn")
        self.start_btn.clicked.connect(self._on_start)
        self.stop_btn = QPushButton("■  STOP")
        self.stop_btn.setObjectName("stop_btn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        lay.addWidget(self.start_btn)
        lay.addWidget(self.stop_btn)
        return grp

    def _build_status_group(self):
        grp = StyledGroupBox("Status")
        lay = QVBoxLayout(grp)
        self.status_label = QLabel("IDLE")
        self.status_label.setStyleSheet(f"color: {YELLOW}; font-weight: bold; font-size: 14px;")
        lay.addWidget(self.status_label)
        self.step_label = QLabel("-")
        self.read_label = QLabel("Last read: -")
        self.cycle_label = QLabel("Cycle: -")
        self.ron_label = QLabel("R_ON:  -")
        self.roff_label = QLabel("R_OFF: -")
        self.ratio_label = QLabel("Ratio: -")
        self.pass_label = QLabel("Passed: -")
        for lbl in (self.step_label, self.read_label, self.cycle_label, self.ron_label,
                    self.roff_label, self.ratio_label, self.pass_label):
            lbl.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px;")
            lbl.setWordWrap(True)
            lay.addWidget(lbl)
        lay.addWidget(QLabel("Verdict:"))
        self.verdict_label = QLabel("-")
        self.verdict_label.setWordWrap(True)
        self.verdict_label.setStyleSheet(f"color: {GREEN}; font-size: 12px;")
        lay.addWidget(self.verdict_label)
        return grp

    def _build_export_group(self):
        grp = StyledGroupBox("Export")
        lay = QVBoxLayout(grp)
        b1 = QPushButton("Save Plots as PNG")
        b1.clicked.connect(self._on_export_png)
        b2 = QPushButton("Open Data Folder")
        b2.clicked.connect(self._on_open_data)
        lay.addWidget(b1)
        lay.addWidget(b2)
        return grp

    # ── plot tabs ────────────────────────────────────────────────────────────
    def _plot(self, title, xl, xu, yl, yu, logy=False, logx=False):
        pw = pg.PlotWidget(title=title)
        pw.setLabel("bottom", xl, units=xu)
        pw.setLabel("left", yl, units=yu)
        pw.showGrid(x=True, y=True, alpha=0.15)
        pw.setLogMode(x=logx, y=logy)
        return pw

    def _build_iv_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        self.logi_check = QCheckBox("log |I| axis")
        self.logi_check.toggled.connect(self._on_log_toggle)
        lay.addWidget(self.logi_check)
        self._iv_plot_widget = self._plot("I-V Characteristic", "Voltage", "V", "Current", "A")
        self._iv_plot_widget.addLegend(offset=(10, 10))
        self._iv_current_curve = self._iv_plot_widget.plot(
            [], [], pen=pg.mkPen(PLOT_COLORS[0], width=2), name="Current step")
        self._rv_plot_widget = self._plot("Resistance vs Voltage (points at the limit hidden)",
                                          "Voltage", "V", "Resistance", "Ω", logy=True)
        self._rv_current_curve = self._rv_plot_widget.plot([], [], pen=pg.mkPen(YELLOW, width=2))
        self._iv_archived, self._rv_archived = [], []
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self._iv_plot_widget)
        sp.addWidget(self._rv_plot_widget)
        sp.setStretchFactor(0, 6)
        sp.setStretchFactor(1, 4)
        lay.addWidget(sp)
        return w

    def _on_log_toggle(self, on):
        self._iv_plot_widget.setLogMode(x=False, y=on)
        self._iv_plot_widget.setLabel("left", "|Current|" if on else "Current", units="A")
        self._redraw_current_trace()

    def _iv_y(self, i_list):
        arr = np.asarray(i_list, dtype=float)
        if self.logi_check.isChecked():
            return np.where(np.abs(arr) > 1e-15, np.abs(arr), 1e-15)
        return arr

    def _build_cycles_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self._r_cyc_plot = self._plot("R_ON and R_OFF (from reads) vs cycle", "Cycle #", "",
                                      "Resistance", "Ω", logy=True)
        self._r_cyc_plot.addLegend(offset=(10, 10))
        self._ron_curve = self._r_cyc_plot.plot([], [], pen=pg.mkPen(ACCENT, width=1),
                                                symbol="o", symbolSize=6,
                                                symbolBrush=ACCENT, name="R_ON")
        self._roff_curve = self._r_cyc_plot.plot([], [], pen=pg.mkPen(YELLOW, width=1),
                                                 symbol="s", symbolSize=6,
                                                 symbolBrush=YELLOW, name="R_OFF")
        self._ratio_plot = self._plot("R_OFF / R_ON vs cycle", "Cycle #", "", "Ratio", "",
                                      logy=True)
        self._ratio_curve = self._ratio_plot.plot([], [], pen=pg.mkPen(GREEN, width=1),
                                                  symbol="o", symbolSize=6, symbolBrush=GREEN)
        lay.addWidget(self._r_cyc_plot, 3)
        lay.addWidget(self._ratio_plot, 2)
        return w

    def _build_vswitch_tab(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        self._vset_plot = self._plot("Vset vs Cycle", "Cycle #", "", "Vset", "V")
        self._vset_curve = self._vset_plot.plot([], [], pen=None, symbol="o", symbolSize=6,
                                                symbolBrush=GREEN)
        self._vreset_plot = self._plot("Vreset vs Cycle", "Cycle #", "", "Vreset", "V")
        self._vreset_curve = self._vreset_plot.plot([], [], pen=None, symbol="o",
                                                    symbolSize=6, symbolBrush=RED)
        lay.addWidget(self._vset_plot)
        lay.addWidget(self._vreset_plot)
        return w

    def _build_steps_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self._steps_plot = self._plot("Read R after each forming / RESET step", "Sweep peak V",
                                      "V", "R after step", "Ω", logy=True)
        self._steps_curve = self._steps_plot.plot([], [], pen=pg.mkPen("#bc8cff", width=1),
                                                  symbol="o", symbolSize=7,
                                                  symbolBrush="#bc8cff")
        lay.addWidget(self._steps_plot)
        return w

    def _build_reads_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self._reads_plot = self._plot("Every read in this run", "Time since start", "s",
                                      "R (device)", "Ω", logy=True)
        self._reads_curve = self._reads_plot.plot([], [], pen=None, symbol="o", symbolSize=5,
                                                  symbolBrush=ACCENT)
        self._noise_plot = self._plot("Noise-floor run: current at 0 V", "Point #", "",
                                      "Current", "A")
        self._noise_curve = self._noise_plot.plot([], [], pen=pg.mkPen(TEXT_DIM, width=1))
        lay.addWidget(self._reads_plot, 3)
        lay.addWidget(self._noise_plot, 2)
        return w

    def _build_log_tab(self):
        self._log_edit = QTextEdit()
        self._log_edit.setReadOnly(True)
        return self._log_edit

    # ── connection (same as version 1) ───────────────────────────────────────
    def _on_connect(self):
        if self._instrument is not None:
            self._instrument.close()
            self._instrument = None
            self.connect_btn.setText("Connect")
            self.sim_check.setEnabled(True)
            self._log("Instrument disconnected.")
            return
        try:
            if self.sim_check.isChecked():
                self._instrument = SimulatedKeithley()
                self._log(f"Connected (simulation): {self._instrument.resource_name}")
            else:
                resource = self.visa_edit.text().strip()
                self._instrument = Keithley2450(resource)
                self._log(f"Connected: {resource}")
            self.connect_btn.setText("Disconnect")
            self.sim_check.setEnabled(False)     # so the SIM_ tag always matches
        except Exception as e:                    # noqa: BLE001
            QMessageBox.critical(self, "Connection Error", str(e))
            self._log(f"ERROR: {e}")

    # ── start / stop ─────────────────────────────────────────────────────────
    def _identity(self) -> Optional[Dict]:
        dev = self.device_edit.text().strip()
        if not dev:
            QMessageBox.warning(self, "Device ID required",
                                "Enter the pad / device ID (e.g. P07) before starting.\n"
                                "Use the same ID whenever you return to the same pad, so "
                                "repeated runs are not counted as new devices.")
            self.device_edit.setFocus()
            return None
        anneal_text = self.anneal_combo.currentText().strip()
        try:
            anneal = float(anneal_text) if anneal_text else None
            if anneal is not None and (not np.isfinite(anneal) or anneal < 0):
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid anneal temperature",
                                "Enter a temperature in °C, such as 550, or leave it blank.")
            return None
        area = self.area_edit.text().strip()
        try:
            area_v = float(area) if area else None
        except ValueError:
            QMessageBox.warning(self, "Invalid pad area", "Pad area must be a number in µm².")
            return None
        stack = self.stack_combo.currentText().strip()
        ratio = self.ratio_combo.currentText().strip()
        return {
            "sample_id": self._sample_id(),
            "holder": self.holder_spin.value(), "position": self.position_spin.value(),
            "stack": stack, "hfzr_ratio": ratio,
            "anneal_C": int(anneal) if anneal is not None and anneal.is_integer() else anneal,
            "device_id": dev, "pad_area_um2": area_v,
            "contact_method": self.contact_combo.currentText().strip(),
            "series_r_ohm": self.series_r_spin.value(),
            "notes": self.notes_edit.text().strip(),
            "sample_name": f"{stack} TiN-HZO-TiN Hf:Zr {ratio}",
            "visa_resource": self.visa_edit.text().strip(),
        }

    def _on_start(self):
        if self._instrument is None:
            QMessageBox.warning(self, "Not connected", "Please connect to the instrument first.")
            return
        ident = self._identity()
        if ident is None:
            return
        key = MODES[self.mode_combo.currentIndex()][0]
        params = self._mode_params(key)
        common = self._common_settings()
        if key == "noise" and QMessageBox.question(
                self, "Lift the probe",
                "The noise floor is measured with the probe LIFTED off the pad "
                "(cables connected as usual). Is the probe lifted?") != QMessageBox.Yes:
            return
        if key == "read" and params.get("pristine"):
            nxt = DeviceLog(DATA_DIR).next_run_no(ident["sample_id"], ident["device_id"],
                                                  bool(getattr(self._instrument, "is_simulated", False)))
            if nxt > 1 and QMessageBox.question(
                    self, "Pad already measured",
                    f"{ident['device_id']} on {ident['sample_id']} already has {nxt - 1} run(s), "
                    "so it is probably not pristine any more. Save this read as the pristine "
                    "value anyway?") != QMessageBox.Yes:
                return
        self._update_identity_info()
        self._clear_plots()
        self._run_mode = key
        self._worker = ProtocolWorker(
            self._instrument, key, common, params, ident,
            simulation=bool(getattr(self._instrument, "is_simulated", False)),
            icc_for_name=self._icc_for_name(key, params),
            extra={"pristine_median": self._pristine_median, "pristine_n": self._pristine_n})
        wk = self._worker
        wk.point_ready.connect(self._on_point)
        wk.read_ready.connect(self._on_read)
        wk.record_ready.connect(self._on_record)
        wk.log_msg.connect(self._log)
        wk.status_msg.connect(self.step_label.setText)
        wk.finished_run.connect(self._on_finished)
        wk.error.connect(self._on_worker_error)
        wk.start()
        self._set_running(True)
        self._set_status("RUNNING", ACCENT)
        self.verdict_label.setText("-")
        self._log(f"Started '{MODES[self.mode_combo.currentIndex()][1]}' on "
                  f"{ident['sample_id']} / {ident['device_id']}")
        if key in ("cycling", "classic"):
            self._tabs.setCurrentIndex(1 if key == "cycling" else 0)
        elif key in ("forming", "reset", "screen"):
            self._tabs.setCurrentIndex(0)
        elif key in ("read", "retention", "noise"):
            self._tabs.setCurrentIndex(4)

    def _set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.mode_combo.setEnabled(not running)
        self.mode_stack.setEnabled(not running)
        self.connect_btn.setEnabled(not running)
        for w in self._ident_widgets:
            w.setEnabled(not running)

    def _on_stop(self):
        if self._worker:
            self._worker.request_stop()
            self._log("Stop requested… (output goes to 0 V and OFF)")

    # ── live data ────────────────────────────────────────────────────────────
    def _clear_plots(self):
        self._reset_buffers()
        for c in self._iv_archived:
            self._iv_plot_widget.removeItem(c)
        for c in self._rv_archived:
            self._rv_plot_widget.removeItem(c)
        self._iv_archived.clear()
        self._rv_archived.clear()
        for c in (self._iv_current_curve, self._rv_current_curve, self._ron_curve,
                  self._roff_curve, self._ratio_curve, self._vset_curve, self._vreset_curve,
                  self._steps_curve, self._reads_curve, self._noise_curve):
            c.setData([], [])
        for lbl, txt in ((self.read_label, "Last read: -"), (self.cycle_label, "Cycle: -"),
                         (self.ron_label, "R_ON:  -"), (self.roff_label, "R_OFF: -"),
                         (self.ratio_label, "Ratio: -"), (self.pass_label, "Passed: -"),
                         (self.step_label, "-")):
            lbl.setText(txt)

    def _archive_trace(self):
        if len(self._v_buf) < 2:
            return
        step = self._trace_key[0] if self._trace_key else ""
        color = STEP_COLORS.get(step, PLOT_COLORS[len(self._iv_archived) % len(PLOT_COLORS)])
        iv = self._iv_plot_widget.plot(self._v_buf, self._iv_y(self._i_buf),
                                       pen=pg.mkPen(color, width=1.1))
        self._iv_archived.append(iv)
        v, r = self._rv_data(self._v_buf, self._i_buf)
        rv = self._rv_plot_widget.plot(v, r, pen=pg.mkPen(color, width=1.1))
        self._rv_archived.append(rv)
        while len(self._iv_archived) > MAX_ARCHIVED_TRACES:
            self._iv_plot_widget.removeItem(self._iv_archived.pop(0))
        while len(self._rv_archived) > MAX_ARCHIVED_TRACES:
            self._rv_plot_widget.removeItem(self._rv_archived.pop(0))

    @staticmethod
    def _rv_data(v_list, i_list):
        v = np.asarray(v_list, dtype=float)
        i = np.asarray(i_list, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.abs(v / i)
        ok = np.isfinite(r) & (r > 0) & (np.abs(v) >= 0.05)
        # hide points at the current limit: the "R" there is just V / limit
        if ok.sum() > 3:
            imax = np.nanmax(np.abs(i))
            ok &= np.abs(i) < 0.95 * imax if imax > 0 else ok
        return v[ok], r[ok]

    def _redraw_current_trace(self):
        self._iv_current_curve.setData(self._v_buf, self._iv_y(self._i_buf) if self._i_buf else [])

    def _on_point(self, v: float, i: float, step: str, cycle: int):
        # Only store here; the 10 Hz timer redraws (keeps the GUI responsive
        # even when points arrive faster than they can be drawn).
        if step == "NOISE":
            self._noise_buf.append(i)
            self._dirty = True
            return
        key = (step, cycle)
        if key != self._trace_key:
            self._archive_trace()
            self._v_buf, self._i_buf = [], []
            self._trace_key = key
            color = STEP_COLORS.get(step, PLOT_COLORS[0])
            self._iv_current_curve.setPen(pg.mkPen(color, width=2.2))
        self._v_buf.append(v)
        self._i_buf.append(i)
        self._dirty = True

    def _refresh_live(self):
        if not self._dirty:
            return
        self._dirty = False
        self._redraw_current_trace()
        rv_v, rv_r = self._rv_data(self._v_buf, self._i_buf)
        self._rv_current_curve.setData(rv_v, rv_r)
        if self._noise_buf:
            self._noise_curve.setData(np.arange(len(self._noise_buf)), self._noise_buf)

    def _on_read(self, rd: Dict):
        r = rd.get("r_device_ohm")
        flag = "" if rd.get("above_noise") is not False else "  ⚠ below noise"
        self.read_label.setText(f"Last read ({rd['label']}): {fmt_r(r)}  "
                                f"I = {rd['i_mean_A']:.3g} A{flag}")
        if r:
            self._read_t.append(rd["time_s"])
            self._read_r.append(r)
            self._reads_curve.setData(self._read_t, self._read_r)

    def _on_record(self, rec: Dict):
        kind = rec.get("record")
        if kind in ("FORM_STEP", "RESET_STEP"):
            r = rec.get("r_after_ohm")
            if r and np.isfinite(r):
                self._step_v.append(rec["v_peak_V"])
                self._step_r.append(r)
                self._steps_curve.setData(self._step_v, self._step_r)
            return
        if kind not in ("CYCLE", "LOOP"):
            return
        c = rec["cycle_index"]
        nan = float("nan")

        def val(x):
            return x if x is not None and np.isfinite(x) else nan

        self._cyc.append(c)
        self._ron.append(val(rec.get("ron")))
        self._roff.append(val(rec.get("roff")))
        self._ratio.append(val(rec.get("on_off_ratio")))
        self._vset.append(val(rec.get("vset")))
        self._vreset.append(val(rec.get("vreset")))
        conn = "finite"
        self._ron_curve.setData(self._cyc, self._ron, connect=conn)
        self._roff_curve.setData(self._cyc, self._roff, connect=conn)
        self._ratio_curve.setData(self._cyc, self._ratio, connect=conn)
        self._vset_curve.setData(self._cyc, self._vset, connect=conn)
        self._vreset_curve.setData(self._cyc, self._vreset, connect=conn)
        if rec.get("switching"):
            self._pass_count += 1
        self.cycle_label.setText(f"Cycle: {c}")
        self.ron_label.setText(f"R_ON:  {fmt_r(rec.get('ron'))}")
        self.roff_label.setText(f"R_OFF: {fmt_r(rec.get('roff'))}")
        ratio = rec.get("on_off_ratio")
        self.ratio_label.setText(f"Ratio: {ratio:.3g}" if ratio else "Ratio: -")
        self.pass_label.setText(f"Passed: {self._pass_count}/{c}  "
                                f"(this cycle: {'PASS' if rec.get('switching') else 'fail'})")

    def _on_finished(self, status: str, summary: Dict):
        self._refresh_live()
        self._archive_trace()
        self._v_buf, self._i_buf = [], []
        self._redraw_current_trace()
        self._set_running(False)
        color = {"completed": GREEN, "stopped": YELLOW}.get(status, RED)
        self._set_status(status.upper(), color)
        verdict = summary.get("verdict", "-")
        self.verdict_label.setText(verdict)
        self.verdict_label.setStyleSheet(f"color: {color}; font-size: 12px;")
        self._log(f"Run {status}: {verdict}")
        if self._run_mode == "noise" and status == "completed" and summary.get("noise_floor_A"):
            self.noise_spin.setText(f"{summary['noise_floor_A']:.3g}")
            self._log("Noise floor stored for the following runs.")
        if self._worker and self._worker.recorder:
            rec = self._worker.recorder
            self._log(f"Folder      -> {rec.folder}")
            self._log(f"Run info    -> {os.path.basename(rec.metadata_path)}")
            self._log(f"Device log  -> {rec.log.path}")
        self._update_identity_info()

    def _on_worker_error(self, msg: str):
        QMessageBox.critical(self, "Measurement Error", msg)
        self._log(f"ERROR: {msg}")

    # ── export ───────────────────────────────────────────────────────────────
    def _on_export_png(self):
        folder = QFileDialog.getExistingDirectory(self, "Select folder for PNG export")
        if not folder:
            return
        tag = (self._worker.recorder.run_id if self._worker and self._worker.recorder
               else datetime.now().strftime("%Y%m%d_%H%M%S"))
        for name, widget in [("iv_curve", self._iv_plot_widget), ("r_v", self._rv_plot_widget),
                             ("r_on_off_cycle", self._r_cyc_plot), ("ratio_cycle", self._ratio_plot),
                             ("vset_cycle", self._vset_plot), ("vreset_cycle", self._vreset_plot),
                             ("form_reset_steps", self._steps_plot), ("reads", self._reads_plot),
                             ("noise", self._noise_plot)]:
            path = os.path.join(folder, f"{name}__{tag}.png")
            pg.exporters.ImageExporter(widget.plotItem).export(path)
        self._log(f"Plots exported to {folder}")

    def _on_open_data(self):
        import subprocess
        os.makedirs(DATA_DIR, exist_ok=True)
        if sys.platform == "win32":
            subprocess.Popen(f'explorer "{DATA_DIR}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", DATA_DIR])
        else:
            subprocess.Popen(["xdg-open", DATA_DIR])

    def _set_status(self, text: str, color: str):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 14px;")

    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._log_edit.append(f"[{ts}] {msg}")

    def closeEvent(self, event):
        if self._worker and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(5000)
        if self._instrument:
            self._instrument.close()
        event.accept()


# ═══════════════════════════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Memristor Tester")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
