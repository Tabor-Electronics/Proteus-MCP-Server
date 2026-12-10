"""Exercise every tool against the simulator -- no hardware needed.
The simulator loops TX channel N back to RX channel N, so what is played can be measured.
Run:  pytest"""
import numpy as np
import pytest

from proteus_mcp import server as s


@pytest.fixture(autouse=True)
def sim():
    s.connect(backend="sim")
    yield
    s.disconnect()


def sent(cmd_prefix):
    return [c for c in s.S.p.t.history if c.startswith(cmd_prefix)]


def test_connect_reports_the_instrument():
    info = s.instrument_info()
    assert info["dac_bits"] == 16 and info["channels"] == 4
    assert s.scpi_query("*IDN?")["response"].startswith("Tabor")


def test_generate_waveform_uses_the_proven_direct_sequence():
    s.scpi_write(":INST:CHAN 1")
    s.scpi_write(":SOUR:INT X8")                       # left over from IQ use
    r = s.generate_waveform(channel=1, shape="sine", frequency_hz=1e9, sample_rate=9e9)
    assert r["actual_hz"] == pytest.approx(1e9) and r["errors"] == []
    assert r["samples"] % 64 == 0 and r["dac_bits"] == 16
    assert ":SOUR:MODE DIR" in sent(":SOUR:MODE") and ":SOUR:INT NONE" in sent(":SOUR:INT")
    st = s.channel_status(1)
    assert st["mode"] == "DIR" and st["interpolation"] == "NONE" and st["output"] == "ON"


@pytest.mark.parametrize("shape", ["square", "pulse", "triangle", "ramp", "dc", "noise"])
def test_every_shape_plays(shape):
    r = s.generate_waveform(channel=2, shape=shape, frequency_hz=10e6, sample_rate=2.5e9,
                            duty_cycle=0.25)
    assert r["errors"] == [] and r["samples"] >= 1024


def test_unknown_shape_and_nyquist_are_refused():
    with pytest.raises(ValueError):
        s.generate_waveform(channel=1, shape="banana", frequency_hz=1e6, sample_rate=1e9)
    with pytest.raises(ValueError):
        s.generate_waveform(channel=1, shape="sine", frequency_hz=2e9, sample_rate=2.5e9)


def test_direct_tone_is_seen_on_the_scope():
    s.generate_waveform(channel=1, shape="sine", frequency_hz=500e6, sample_rate=9e9)
    r = s.capture_spectrum(rx_channel=1, sample_rate=5.4e9, length=19200)
    assert r["peaks"][0]["freq_hz"] == pytest.approx(500e6, abs=2 * r["resolution_hz"])


def test_configure_channel_and_output():
    st = s.configure_channel(channel=2, amplitude_vpp=0.3, output_on=False)
    assert st["amplitude_vpp"] == "0.3" and st["output"] == "OFF"
    assert s.output(2, True)["output"] == "ON"


def test_upload_file_is_padded_and_played(tmp_path):
    f = tmp_path / "w.npy"
    np.save(f, np.sin(np.linspace(0, 20 * np.pi, 1000)))
    r = s.upload_waveform_file(channel=1, path=str(f), sample_rate=2.5e9)
    assert r["samples"] == 1024 and r["errors"] == []


def test_plan_waveform_matches_what_plays():
    p = s.plan_waveform(1.5e9, 9e9)
    assert p["actual_hz"] == pytest.approx(1.5e9) and p["segment_length"] % 64 == 0


@pytest.mark.parametrize("signal, metric", [("16QAM", "EVM rms (%)"), ("AM", "AM depth (%)"),
                                            ("Pulse", "Pulse width (s)")])
def test_rf_signal_measures_back(signal, metric):
    r = s.play_rf_signal(channel=1, signal=signal, center_freq_hz=2.2e9, am_depth=60,
                         mod_freq=5e6, pulse_width=2e-6, pri=20e-6)
    assert r["dac_rate"] == pytest.approx(9e9) and r["errors"] == []
    assert s.channel_status(1)["mode"] == "DUC"
    m = s.measure_rf(rx_channel=1)["metrics"]               # defaults: what was just played
    if signal == "16QAM":
        assert m[metric] < 2 and m["IQ sign from"] == "TX symbols"
    elif signal == "AM":
        assert m[metric] == pytest.approx(60, abs=3)
    else:
        assert m[metric] == pytest.approx(2e-6, rel=0.05)


def test_impairments_show_up_in_the_measurement():
    s.play_rf_signal(channel=1, signal="16QAM", center_freq_hz=1e9,
                     impairments={"snr_db": 25})
    assert s.measure_rf()["metrics"]["MER (dB)"] == pytest.approx(25, abs=2.5)


def test_iq_rate_limits_are_refused():
    with pytest.raises(ValueError, match="2.5 GS/s"):
        s.play_rf_signal(channel=1, signal="Tone", center_freq_hz=1e9, iq_rate=3e9,
                         interpolation=2)


def test_measure_needs_something_to_measure():
    with pytest.raises(ValueError):
        s.measure_rf()


@pytest.mark.parametrize("kw, host, port", [
    ({"backend": "socket", "host": "192.168.1.50"}, "192.168.1.50", 5025),
    ({"backend": "visa", "resource": "TCPIP0::10.0.0.7::5026::SOCKET"}, "10.0.0.7", 5026),
    ({"backend": "visa", "host": "10.0.0.8"}, "10.0.0.8", 5025),
])
def test_lan_backends_map_to_the_driver(monkeypatch, kw, host, port):
    calls = []
    monkeypatch.setattr(s.Proteus, "connect", lambda kind, **o: calls.append((kind, o)) or "p")
    _, via = s._open(**kw)
    assert calls == [("lan", {"host": host, "port": port})] and via == f"LAN {host}:{port}"


def test_bad_backend_is_refused():
    with pytest.raises(ValueError):
        s._open("serial")


def test_readonly_blocks_changes(monkeypatch):
    monkeypatch.setattr(s, "READONLY", True)
    with pytest.raises(PermissionError):
        s.generate_waveform(channel=1, shape="sine", frequency_hz=1e6, sample_rate=1e9)
    with pytest.raises(PermissionError):
        s.play_rf_signal(channel=1, signal="Tone", center_freq_hz=1e9)
    assert s.scpi_query("*IDN?")["response"]                # reading still works
