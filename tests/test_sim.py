"""Exercise every tool against the simulator -- no hardware needed.
Run:  python -m pytest tests   (or just: python tests/test_sim.py)"""
import numpy as np
from proteus_mcp import server as s
from proteus_mcp import waveforms as wf


def test_end_to_end(tmp_path=None):
    info = s.connect(backend="sim")
    assert info["dac_bits"] == 16 and info["channels"] == 4
    r = s.generate_waveform(channel=1, shape="sine", frequency_hz=10e6, sample_rate=2.5e9)
    assert r["samples"] % 64 == 0 and r["bytes"] == 2 * r["samples"]
    assert abs(r["actual_hz"] - 10e6) < 1
    st = s.configure_channel(channel=2, amplitude_vpp=0.3, output_on=False)
    assert st["amplitude_vpp"] == "0.3" and st["output"] == "OFF"
    assert s.scpi_query("*IDN?")["response"].startswith("Tabor")
    print("\n".join(s.S.t.log))


def test_plan_and_block():
    p = wf.plan_segment(1e6, 2.5e9)
    assert p.length % 64 == 0 and p.length >= 1024
    from proteus_mcp.transports import ieee_block
    assert ieee_block(b"x" * 4000)[:6] == b"#44000"
    codes = np.frombuffer(wf.to_dac_bytes(np.array([-1, 0, 1.0]), 16), "<u2")
    assert list(codes) == [0, 32768, 65535]


if __name__ == "__main__":
    test_end_to_end(); test_plan_and_block(); print("all passed")
