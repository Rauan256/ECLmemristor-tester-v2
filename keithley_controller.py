"""
keithley_controller.py
======================
Instrument control module for Keithley 2450 SourceMeter.
Handles VISA communication, SCPI commands, and voltage sweeping.

Device: Keithley 2450 SourceMeter
DUT:    TiN–HZO–TiN memristor (capacitor stack)

The connection works exactly as before: type the VISA resource string
(USB0::0x05E6::0x2450::...::INSTR or TCPIP0::<ip>::inst0::INSTR) and press
Connect. Version 2 only *adds* methods used by the new measurement protocols
(separate compliance per step, separate NPLC for reads, measured-voltage
readback). Everything the old GUI called still exists with the same names.
"""

import time
import numpy as np
from typing import Optional, Callable, Tuple
import logging

logger = logging.getLogger(__name__)

# ── Try to import pyvisa; fall back to a simulator for offline testing ──────
try:
    import pyvisa
    PYVISA_AVAILABLE = True
except ImportError:
    PYVISA_AVAILABLE = False
    logger.warning("PyVISA not found. Only SIMULATION mode is available.")

# The 2450 returns 9.9e37 for an over-range reading
OVERFLOW_VALUE = 9.0e37


# ═══════════════════════════════════════════════════════════════════════════════
class SimulatedKeithley:
    """
    Offline simulator that mimics a Keithley 2450 connected to a TiN/HZO/TiN
    pad. It is deliberately *realistic in the ways that matter for testing the
    protocols*:

    • a pristine pad is an insulator (~50 GΩ) and needs FORMING (~2.6 V)
    • after forming it switches bipolar: SET at about +1.0 V, RESET at -1.0 V
    • the LRS resistance depends on the SET compliance (R_LRS ≈ 0.5 V / Icc)
    • RESET only works if the compliance during RESET lets enough current flow
      (this reproduces the "one compliance for the whole loop" problem)
    • forming with a very high compliance gives a hard breakdown that never
      resets
    • reads are noisy; NPLC < 1 adds 50 Hz hum
    • in compliance, the *measured* voltage drops below the programmed one

    It is only a test double: never use simulated files as data. Files written
    in simulation mode are prefixed with SIM_.
    """

    def __init__(self, seed: Optional[int] = None, realtime: bool = True):
        self._rng = np.random.default_rng(seed)
        self._realtime = realtime        # mimic the real time per reading
        self._voltage = 0.0
        self._compliance = 0.01          # A
        self._nplc = 0.1
        self._output = False
        # device state
        self._formed = False
        self._broken = False
        self._lrs = False
        self._r_pristine = 5e10
        self._r_hrs = 3e5
        self._r_lrs = 1.5e4
        self._vform = 2.6 + self._rng.uniform(-0.2, 0.2)
        self._new_thresholds()
        logger.info("SimulatedKeithley initialised (no hardware required).")

    # --- private helpers ---------------------------------------------------
    def _new_thresholds(self):
        self._vset = 1.0 + self._rng.uniform(-0.15, 0.15)
        self._vreset = -1.0 + self._rng.uniform(-0.15, 0.15)

    def _resistance(self) -> float:
        if self._broken:
            return 2e3
        if not self._formed:
            return self._r_pristine
        return self._r_lrs if self._lrs else self._r_hrs

    def _update_state(self, v: float):
        if self._broken:
            return
        if not self._formed:
            if v >= self._vform:
                if self._compliance > 3e-4:
                    self._broken = True          # hard breakdown
                else:
                    self._formed = True
                    self._lrs = True
                    self._r_lrs = float(np.clip(0.5 / self._compliance, 1.5e3, 2e5))
            return
        if not self._lrs and v >= self._vset:
            self._lrs = True
            self._r_lrs = float(np.clip(0.5 / self._compliance, 1.5e3, 2e5)
                                * self._rng.uniform(0.85, 1.15))
            self._new_thresholds()
        elif self._lrs and v <= self._vreset:
            needed = 0.6 * abs(self._vreset) / self._r_lrs
            if self._compliance >= needed:
                self._lrs = False
                # slow degradation of HRS, like in the real data
                self._r_hrs = max(self._r_hrs * self._rng.uniform(0.90, 0.99), 3e4)
                self._new_thresholds()

    def _simulate(self, voltage: float) -> Tuple[float, float]:
        if self._realtime:
            # one reading takes NPLC × 20 ms (50 Hz) plus ~2 ms of bus overhead
            time.sleep(self._nplc * 0.02 + 0.002)
        self._update_state(voltage)
        r = self._resistance()
        i = voltage / r
        i += i * self._rng.normal(0, 0.01)
        hum = 4e-11 if self._nplc < 1 else 2e-12
        i += self._rng.normal(0, 2e-12) + hum * np.sin(self._rng.uniform(0, 2 * np.pi))
        v_meas = voltage
        if abs(i) > self._compliance:
            i = float(np.sign(i) * self._compliance)
            v_meas = i * r                        # source drops in compliance
        return float(v_meas), float(i)

    # --- public interface (mirrors Keithley2450 API) -----------------------
    def configure(self, compliance: float, nplc: float, current_range: Optional[float] = None):
        self._compliance = compliance
        self._nplc = nplc

    def set_compliance(self, compliance: float):
        self._compliance = compliance

    def set_nplc(self, nplc: float):
        self._nplc = nplc

    def set_current_range(self, current_range: Optional[float]):
        pass

    def set_voltage(self, voltage: float):
        self._voltage = voltage

    def measure_current(self) -> float:
        return self._simulate(self._voltage)[1]

    def measure_vi(self) -> Tuple[float, float]:
        return self._simulate(self._voltage)

    def output_on(self):
        self._output = True

    def output_off(self):
        self._voltage = 0.0
        self._output = False

    def close(self):
        logger.debug("Sim connection closed")

    @property
    def resource_name(self):
        return "SIMULATED::Keithley2450"

    @property
    def is_simulated(self) -> bool:
        return True


# ═══════════════════════════════════════════════════════════════════════════════
class Keithley2450:
    """
    Real Keithley 2450 SCPI driver via PyVISA.

    Typical VISA resource string (USB):
        USB0::0x05E6::0x2450::XXXXXXX::INSTR
    or (LAN):
        TCPIP0::10.1.198.37::inst0::INSTR

    Usage
    -----
    k = Keithley2450("USB0::0x05E6::0x2450::04572561::INSTR")
    k.configure(compliance=1e-3, nplc=0.1)
    k.output_on()
    k.set_voltage(1.0)
    i = k.measure_current()
    k.output_off()
    k.close()
    """

    def __init__(self, resource_name: str, timeout_ms: int = 25_000):
        if not PYVISA_AVAILABLE:
            raise RuntimeError("PyVISA is not installed. Run: pip install pyvisa pyvisa-py")

        # Same connection approach as version 1
        rm = pyvisa.ResourceManager()
        self._inst = rm.open_resource(resource_name)
        self._inst.timeout = timeout_ms
        self._inst.chunk_size = 102400
        self._resource_name = resource_name
        self._readback_ok = True
        self._readback_checked = False

        # Reset and clear
        self._write("*RST")
        self._write("*CLS")
        logger.info(f"Connected to: {self._query('*IDN?')}")

    # --- low-level helpers --------------------------------------------------
    def _write(self, cmd: str):
        logger.debug(f"WRITE: {cmd}")
        self._inst.write(cmd)

    def _query(self, cmd: str) -> str:
        logger.debug(f"QUERY: {cmd}")
        return self._inst.query(cmd).strip()

    # --- public interface ---------------------------------------------------
    def configure(self, compliance: float = 1e-3, nplc: float = 0.1,
                  current_range: Optional[float] = None):
        """
        Set up the instrument for a voltage-sourcing / current-measuring run.
        Called ONCE at the start of a run (it contains *RST). Between steps of
        a protocol only set_compliance / set_nplc / set_current_range are used,
        so no setting is silently reset in the middle of a measurement.

        Parameters
        ----------
        compliance : float
            Current compliance limit in Amperes.
        nplc : float
            Number of power-line cycles per measurement (0.01 … 10).
        current_range : float or None
            None = auto range. A value fixes the measure range (helps the
            current limit react faster during SET).
        """
        cmds = [
            "*RST",
            ":ROUT:TERM FRON",
            ":SOUR:FUNC VOLT",
            ":SOUR:VOLT:RANG 20",          # fixed source range
            ":SOUR:VOLT:READ:BACK ON",     # record the measured source voltage
            f":SOUR:VOLT:ILIM {compliance:.3e}",
            ":SENS:FUNC 'CURR'",
            ":SENS:CURR:RANG:AUTO ON",
            f":SENS:CURR:NPLC {nplc}",
            ":OUTP OFF",
        ]
        for cmd in cmds:
            self._write(cmd)
        if current_range:
            self.set_current_range(current_range)
        logger.info(f"Configured: compliance={compliance} A, NPLC={nplc}")

    def set_compliance(self, compliance: float):
        """Change the current limit without resetting anything else."""
        self._write(f":SOUR:VOLT:ILIM {compliance:.3e}")

    def set_nplc(self, nplc: float):
        self._write(f":SENS:CURR:NPLC {nplc}")

    def set_current_range(self, current_range: Optional[float]):
        if current_range:
            self._write(":SENS:CURR:RANG:AUTO OFF")
            self._write(f":SENS:CURR:RANG {current_range:.3e}")
        else:
            self._write(":SENS:CURR:RANG:AUTO ON")

    def output_on(self):
        self._write(":OUTP ON")
        logger.debug("Output ON")

    def output_off(self):
        self._write(":SOUR:VOLT 0")
        time.sleep(0.05)
        self._write(":OUTP OFF")
        logger.debug("Output OFF")

    def set_voltage(self, voltage: float):
        self._write(f":SOUR:VOLT {voltage:.6g}")

    def measure_current(self) -> float:
        """Trigger a reading and handle potential buffer sync issues."""
        raw = self._query(":READ?").strip()
        logger.debug(f"RAW READ RESPONSE: {raw}")

        # If the response contains text instead of numbers, clear and try once more
        if "KEITHLEY" in raw or "MODEL" in raw:
            logger.warning("Detected sync error (IDN in buffer). Clearing...")
            self._inst.clear()
            raw = self._query(":READ?").strip()

        parts = [p.strip() for p in raw.split(",") if p.strip()]

        try:
            if len(parts) >= 2:
                return float(parts[1])
            if len(parts) == 1:
                return float(parts[0])
            raise ValueError("Empty response")
        except ValueError:
            raise RuntimeError(f"Non-numeric data from instrument: {raw!r}")

    def measure_vi(self) -> Tuple[float, float]:
        """
        Return (measured source voltage, current).
        Uses READ? with the SOUR buffer element; with source readback ON this is
        the voltage actually present at the terminals (lower than programmed
        when the current limit is active). Falls back to measure_current() and
        NaN voltage if the instrument rejects the command.
        """
        if self._readback_ok:
            first_try = not self._readback_checked
            saved_timeout = self._inst.timeout
            try:
                if first_try:
                    # first use: short timeout, so an instrument that rejects the
                    # command costs a few seconds once instead of 25 s
                    self._inst.timeout = min(saved_timeout, 5000)
                raw = self._query(':READ? "defbuffer1", READ, SOUR').strip()
                if "KEITHLEY" in raw or "MODEL" in raw:
                    self._inst.clear()
                    raw = self._query(':READ? "defbuffer1", READ, SOUR').strip()
                parts = [p.strip() for p in raw.split(",") if p.strip()]
                if len(parts) >= 2:
                    self._readback_checked = True
                    return float(parts[1]), float(parts[0])
            except Exception as exc:          # noqa: BLE001
                logger.warning(f"Voltage readback not available ({exc}); "
                               "falling back to current-only reads.")
                try:
                    self._inst.clear()
                    self._write("*CLS")
                except Exception:              # noqa: BLE001
                    pass
            finally:
                self._inst.timeout = saved_timeout
            self._readback_ok = False
        return float("nan"), self.measure_current()

    def close(self):
        try:
            self.output_off()
        except Exception:
            pass
        self._inst.close()
        logger.info("Instrument connection closed.")

    @property
    def resource_name(self):
        return self._resource_name

    @property
    def is_simulated(self) -> bool:
        return False


# ═══════════════════════════════════════════════════════════════════════════════
class SweepEngine:
    """
    Legacy voltage sweep engine: 0 → +Vmax → 0 → −Vmax → 0
    Kept for backwards compatibility with scripts that import it.
    The GUI now uses protocols.MeasurementSession instead.
    """

    def __init__(self, instrument, vmax: float, step: float, delay: float,
                 compliance: float, nplc: float = 0.1):
        self.instrument = instrument
        self.vmax = abs(vmax)
        self.step = abs(step)
        self.delay = delay
        self.compliance = compliance
        self.nplc = nplc
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def reset_stop(self):
        self._stop_flag = False

    def _build_waveform(self) -> np.ndarray:
        n_half = max(2, int(round(self.vmax / self.step)))
        up = np.linspace(0, self.vmax, n_half + 1)
        down = np.linspace(self.vmax, 0, n_half + 1)[1:]
        neg = np.linspace(0, -self.vmax, n_half + 1)[1:]
        back = np.linspace(-self.vmax, 0, n_half + 1)[1:]
        return np.concatenate([up, down, neg, back])

    def run_cycle(self, on_point: Callable[[float, float], None],
                  on_done: Optional[Callable[[], None]] = None):
        waveform = self._build_waveform()
        inst = self.instrument
        inst.configure(self.compliance, self.nplc)
        inst.set_voltage(0.0)
        inst.output_on()
        try:
            for v in waveform:
                if self._stop_flag:
                    break
                inst.set_voltage(float(v))
                if self.delay > 0:
                    time.sleep(self.delay)
                on_point(float(v), float(inst.measure_current()))
        finally:
            inst.set_voltage(0.0)
            time.sleep(0.05)
            inst.output_off()
            if on_done:
                on_done()
