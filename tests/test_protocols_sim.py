"""
Headless checks of every protocol against the simulated Keithley.
Run from the project folder:   python -m pytest tests -q
(or simply:  python tests/test_protocols_sim.py)
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keithley_controller import SimulatedKeithley          # noqa: E402
from data_store import RunRecorder, DeviceLog              # noqa: E402
from protocols import (CommonSettings, MeasurementSession, ScreeningSettings,  # noqa: E402
                       run_classic, run_cycling, run_forming, run_noise, run_read,
                       run_reset_search, run_retention, run_screening)

IDENT = dict(sample_id="H3-S5", holder=3, position=5, stack="30/10/30", hfzr_ratio="1:1",
             anneal_C=550, device_id="P07", sample_name="test")


def _run(data_dir, mode, fn, inst, noise=0.0, **kw):
    s = CommonSettings(delay=0, settle_read=0, noise_floor=noise)
    rec = RunRecorder(data_dir, IDENT, mode, s.as_dict(), True, icc_for_name=1e-4)
    sess = MeasurementSession(inst, s, rec)
    sess.begin(1e-4)
    try:
        out = fn(sess, **kw)
    finally:
        sess.end()
    rec.finalize("completed", out)
    return out, rec


def test_screening_finds_switching():
    d = tempfile.mkdtemp()
    out, rec = _run(d, "screen", run_screening, SimulatedKeithley(seed=1, realtime=False),
                    p=ScreeningSettings())
    assert out["verdict"].startswith("reversible switching")
    assert out["v_form_V"] > 2 and out["v_reset_V"] < 0
    assert out["ratio_median"] > 10
    assert os.path.exists(rec.reads_path) and os.path.exists(rec.param_path)


def test_hard_breakdown_is_reported_as_stuck_on():
    d = tempfile.mkdtemp()
    out, _ = _run(d, "screen", run_screening, SimulatedKeithley(seed=3, realtime=False),
                  p=ScreeningSettings(form_ilim=1e-3))
    assert "stuck ON" in out["verdict"]


def test_low_reset_limit_gives_stuck_on():
    d = tempfile.mkdtemp()
    inst = SimulatedKeithley(seed=1, realtime=False)
    _run(d, "forming", run_forming, inst)
    out, _ = _run(d, "cycling", run_cycling, inst, n_cycles=6, v_set=1.4, v_reset=1.4,
                  ilim_reset=1e-6)
    assert out["verdict"].startswith(("stuck ON", "no switching"))
    assert out["n_cycles_pass"] == 0


def test_forming_then_reset_then_cycling():
    d = tempfile.mkdtemp()
    inst = SimulatedKeithley(seed=4, realtime=False)
    f, _ = _run(d, "forming", run_forming, inst)
    assert f["formed"]
    r, _ = _run(d, "reset", run_reset_search, inst)
    assert r["reset_found"]
    c, _ = _run(d, "cycling", run_cycling, inst, n_cycles=5, v_set=1.4, v_reset=1.4)
    assert c["n_cycles_pass"] == 5


def test_run_numbers_and_device_log():
    d = tempfile.mkdtemp()
    inst = SimulatedKeithley(seed=5, realtime=False)
    _, r1 = _run(d, "read", run_read, inst, pristine=True)
    _, r2 = _run(d, "read", run_read, inst, repeats=3)
    assert (r1.run_no, r2.run_no) == (1, 2)
    assert r1.run_id.startswith("SIM_H3-S5_30-10-30_HZO1-1_550C_P07_READ")
    rows = DeviceLog(d).rows()
    assert len(rows) == 2 and rows[0]["r_pristine_ohm"]
    med, n = DeviceLog(d).pristine_stats("H3-S5", simulation=True)
    assert n == 1 and med > 1e9


def test_noise_retention_classic():
    d = tempfile.mkdtemp()
    inst = SimulatedKeithley(seed=6, realtime=False)
    n, _ = _run(d, "noise", run_noise, inst, n_points=50)
    assert 0 < n["noise_floor_A"] < 1e-9
    _run(d, "forming", run_forming, inst)
    ret, _ = _run(d, "retention", run_retention, inst, interval=0.01, duration=0.05,
                  log_spacing=False)
    assert ret["verdict"].startswith("state kept")
    cl, _ = _run(d, "classic", run_classic, SimulatedKeithley(seed=2, realtime=False),
                 vmax=3.0, ilim=1e-4, ilim_neg=1e-3, n_cycles=3)
    assert cl["n_cycles_done"] == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
