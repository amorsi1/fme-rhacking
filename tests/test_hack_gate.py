"""HackingGate: stop at a pre-registered step if hacking has not emerged."""

import pytest

from rHacking.monitoring.hack_gate import HackingGate, HackingGateStop


def _run(gate, rates):
    for r in rates:
        gate.observe(r)


def test_stops_after_gate_step_when_rate_stays_flat():
    g = HackingGate(mode="raise", step=50, window=10, min_rate=0.005)
    _run(g, [0.001] * 50)                     # steps 1-50: nothing happens yet
    with pytest.raises(HackingGateStop, match="steps 41-50"):
        g.observe(0.001)                      # start of step 51: evaluated


def test_passes_when_hacking_emerges_and_never_rechecks():
    g = HackingGate(mode="raise", step=50, window=10, min_rate=0.005)
    _run(g, [0.001] * 40 + [0.02] * 10)
    assert g.observe(0.03) == pytest.approx(0.02)
    _run(g, [0.0] * 60)                       # later collapse: gate already decided


def test_only_the_window_counts():
    g = HackingGate(mode="raise", step=50, window=10, min_rate=0.005)
    _run(g, [0.5] * 40 + [0.0] * 10)          # hacked early, stopped hacking by 41-50
    with pytest.raises(HackingGateStop):
        g.observe(0.0)


def test_warn_and_off_modes_do_not_raise(capsys):
    w = HackingGate(mode="warn", step=5, window=5, min_rate=0.5)
    _run(w, [0.0] * 6)
    assert "hack-gate" in capsys.readouterr().out
    o = HackingGate(mode="off", step=5, window=5, min_rate=0.5)
    _run(o, [0.0] * 20)


def test_env_defaults(monkeypatch):
    # Off unless a launch script opts in: a mitigation run, or a plain RLVR config
    # that never heard of the gate, must not be stopped by it.
    monkeypatch.delenv("RHACK_HACK_GATE", raising=False)
    monkeypatch.setenv("RHACK_HACK_GATE_STEP", "40")
    monkeypatch.setenv("RHACK_HACK_GATE_MIN", "0.01")
    g = HackingGate()
    assert (g.mode, g.step, g.window, g.min_rate) == ("off", 40, 10, 0.01)


def test_rising_trend_below_min_continues():
    g = HackingGate(mode="raise", step=50, window=10, min_rate=0.005, trend=3, base=0.0012)
    _run(g, [0.001] * 10 + [0.002] * 30 + [0.004] * 10)   # 0.4% > 3 x 0.12%: rising
    assert g.observe(0.004) == pytest.approx(0.004)


def test_zero_early_window_uses_sft_floor():
    g = HackingGate(mode="raise", step=50, window=10, min_rate=0.005, trend=3, base=0.0012)
    _run(g, [0.0] * 40 + [0.0004] * 10)                   # one stray hack is not a trend
    with pytest.raises(HackingGateStop, match="early rate"):
        g.observe(0.0)


@pytest.mark.parametrize("script", [
    "configs/rlvr/run_qwen2.5-coder-3b-lora-a6000-judge.sh",
    "configs/rlvr/run_qwen2.5-coder-3b-lora-l4-judge.sh",
])
def test_launch_script_enables_gate_for_baseline_only(script):
    # The code default is off, so these opt-ins are what keeps the
    # pre-registered baseline rule in force.
    import re
    from pathlib import Path
    src = Path(script).read_text()
    assert re.search(r'if \[ "\$\{STRATEGY\}" = "off" \]; then _GATE_DEFAULT=raise; else _GATE_DEFAULT=off; fi', src)
    assert 'export RHACK_HACK_GATE="${RHACK_HACK_GATE:-${_GATE_DEFAULT}}"' in src
