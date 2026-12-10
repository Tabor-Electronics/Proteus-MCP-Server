"""
server.py -- the MCP server. Each @mcp.tool() function becomes a tool that
Claude can call. Claude reads the docstring to decide when and how to use it,
so the docstrings are written for Claude as much as for people.

All instrument work goes through proteus-driver (the shared Tabor Proteus driver,
also used by Proteus Studio and gr-proteus), so the tools use the command sequences
proven on hardware: the right DAC sample size for the model, interpolation switched
off in direct mode, the error queue checked after every command.

Run it directly (`python -m proteus_mcp.server`) and it speaks MCP over
stdin/stdout, which is how Claude Desktop launches local servers.

Startup connection is set with environment variables (all optional):
    PROTEUS_BACKEND   socket | visa | dll | sim     (default: sim)
    PROTEUS_HOST      IP address for the socket or visa backend
    PROTEUS_PORT      default 5025
    PROTEUS_RESOURCE  VISA string, e.g. TCPIP::192.168.1.50::5025::SOCKET
    PROTEUS_SLOT      PXI slot id for the dll backend
    PROTEUS_READONLY  1 = refuse anything that changes what the outputs play
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
from proteus_driver import Proteus, afg
from proteus_driver.analog import analyze_analog
from proteus_driver.digitizer import ADC_MID, Digitizer, ScopeSettings, spectrum_dbfs
from proteus_driver.impairments import IQ_KEYS, Impairments, impair_waveform
from proteus_driver.modulation import MODULATIONS
from proteus_driver.pulse import analyze_pulse
from proteus_driver.rf import VSG, IQReceiver, record_length_for, record_length_for_symbols
from proteus_driver.signals import SIGNALS, build_signal
from proteus_driver.transport import discovery
from proteus_driver.vsa import analyze

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # SDK 1.x called the same class FastMCP
    from mcp.server.fastmcp import FastMCP as _Server

mcp = _Server(
    "tabor-proteus",
    instructions=(
        "Controls a Tabor Electronics Proteus arbitrary waveform generator / transceiver. "
        "Call connect first (or find_instruments if the IP is unknown). For plain waveforms "
        "(sine, square, ...) use generate_waveform: it plays straight to the DAC. For modulated "
        "or RF signals at a carrier (QAM, AM/FM/PM, tones, radar pulses) use play_rf_signal: it "
        "goes through the IQ up-converter. To check a signal, cable TX to RX and use "
        "measure_rf (IQ: EVM, MER, AM depth, pulse width...) or capture_spectrum (real "
        "samples, spectral peaks). Fall back to scpi_write/scpi_query for anything else. "
        "Always report SCPI errors and the actual (not requested) frequency, and turn outputs "
        "off when asked to stop."
    ),
)


# --------------------------------------------------------------------------
# Connection state (one instrument per server process)
# --------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.p: Proteus | None = None
        self.via = ""
        self.channels = 0
        self.idn = ""
        self.last_rf: dict = {}   # what play_rf_signal last played, so measure_rf can match it


S = Session()
READONLY = os.environ.get("PROTEUS_READONLY", "0") == "1"
SHAPES = ("sine", "square", "pulse", "triangle", "ramp", "sawtooth", "dc", "noise",
          "sinc", "gaussian", "exponential")


def _open(backend: str, host: str = "", port: int = 5025,
          resource: str = "", slot: int | None = None) -> tuple[Proteus, str]:
    backend = backend.lower()
    if backend in ("socket", "visa", "lan"):
        if not host and resource:                    # TCPIP::192.168.1.50::5025::SOCKET
            m = re.match(r"TCPIP\d*::([^:]+)(?:::(\d+))?", resource, re.IGNORECASE)
            if not m:
                raise ValueError(f"can't read a host from VISA resource {resource!r}")
            host, port = m.group(1), int(m.group(2) or port)
        if not host:
            raise ValueError(f"{backend} backend needs host (instrument IP)")
        return Proteus.connect("lan", host=host, port=port), f"LAN {host}:{port}"
    if backend == "dll":
        return Proteus.connect("dll", slot_id=slot), f"TEPAdmin.dll slot {slot or 'auto'}"
    if backend == "sim":
        return Proteus.connect("sim"), "simulator (no hardware; TX N loops back to RX N)"
    raise ValueError(f"unknown backend '{backend}' (socket, visa, dll, sim)")


def _inst() -> Proteus:
    if S.p is None:
        raise RuntimeError("Not connected. Call the connect tool first.")
    return S.p


def _guard_write() -> None:
    if READONLY:
        raise PermissionError("Server is in read-only mode (PROTEUS_READONLY=1)")


def _errors() -> list[str]:
    """Drain the instrument error queue. Proteus answers '0, "No error"' when empty."""
    out = []
    for _ in range(20):
        e = _inst().query(":SYST:ERR?").strip()
        if e.startswith(("0", "+0")):
            break
        out.append(e)
    return out


def _clean(v):
    """JSON-friendly numbers: numpy scalars to Python, NaN/inf to None."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _discover() -> None:
    p = _inst()
    S.idn = p.idn
    try:
        S.channels = int(float(p.query(":INST:CHAN? MAX")))
    except Exception:  # noqa: BLE001 - not every firmware answers
        S.channels = 0
    _errors()  # clear anything the probing left behind


# --------------------------------------------------------------------------
# Tools: connection
# --------------------------------------------------------------------------
@mcp.tool()
def connect(backend: str = "sim", host: str = "", port: int = 5025,
            resource: str = "", slot: int | None = None) -> dict:
    """Connect to a Tabor Proteus.

    backend: 'socket' (LAN, needs host), 'visa' (VISA resource string or host; also LAN),
             'dll' (Tabor's TEPAdmin.dll, PXIe; optional slot), or
             'sim' (simulator, no hardware; TX channel N is looped back to RX channel N).
    Returns the *IDN? string, the DAC sample size for direct mode and the channel count.
    """
    disconnect()
    S.p, S.via = _open(backend, host, port, resource, slot)
    _discover()
    return {"connected_via": S.via, "idn": S.idn, "dac_bits": afg.dac_bits_for(1e9, S.p),
            "channels": S.channels, "readonly": READONLY}


@mcp.tool()
def disconnect() -> str:
    """Close the connection to the instrument."""
    if S.p is not None:
        try:
            S.p.close()
        finally:
            S.p = None
            S.last_rf = {}
    return "disconnected"


@mcp.tool()
def find_instruments(include_link_local: bool = False) -> list[dict]:
    """Look for Proteus units on the local network (every adapter), by asking *IDN?
    on port 5025. Use when the user doesn't know the IP address.

    include_link_local: also sweep 169.254.x.x (direct cable, no DHCP). Slower: up to a minute.
    """
    found = discovery.scan(deep_link_local=include_link_local)
    return [{"host": f.host, "port": f.port, "model": f.model, "serial": f.serial,
             "label": f.label()} for f in found]


@mcp.tool()
def instrument_info() -> dict:
    """Return identity, model, DAC sample size, channel count, options and temperature."""
    p = _inst()
    info = {"idn": S.idn, "connected_via": S.via, "dac_bits": afg.dac_bits_for(1e9, p),
            "channels": S.channels}
    for label, get in (("options", lambda: p.options), ("temperature_c", lambda: p.temperature)):
        try:
            info[label] = get()
        except Exception as e:  # noqa: BLE001 - not every firmware answers every query
            info[label] = f"unavailable ({e})"
    _errors()
    return info


# --------------------------------------------------------------------------
# Tools: raw SCPI (the escape hatch for everything not wrapped below)
# --------------------------------------------------------------------------
@mcp.tool()
def scpi_write(command: str) -> dict:
    """Send one SCPI command (no response expected), then report any errors.
    Use for settings not covered by other tools. Example: ':SOUR:VOLT 0.4'.
    Select the channel first (':INST:CHAN 2') for per-channel settings."""
    _guard_write()
    _inst().write(command)
    return {"sent": command, "errors": _errors()}


@mcp.tool()
def scpi_query(command: str) -> dict:
    """Send one SCPI query (containing '?') and return the response.
    Example: ':SOUR:VOLT?' or '*IDN?'."""
    if "?" not in command:
        raise ValueError("Queries must contain '?'. Use scpi_write for commands.")
    resp = _inst().query(command)
    return {"query": command, "response": resp, "errors": _errors()}


@mcp.tool()
def get_errors() -> list[str]:
    """Read and clear the instrument's SCPI error queue."""
    return _errors()


@mcp.tool()
def reset() -> dict:
    """*RST and *CLS: return the instrument to its default state (outputs off)."""
    _guard_write()
    p = _inst()
    with p.lock:
        p.write("*CLS")
        p.write("*RST")
        p.query("*OPC?")
    S.last_rf = {}
    return {"reset": True, "errors": _errors()}


# --------------------------------------------------------------------------
# Tools: channel setup
# --------------------------------------------------------------------------
@mcp.tool()
def configure_channel(channel: int, sample_rate: float | None = None,
                      amplitude_vpp: float | None = None,
                      offset_v: float | None = None,
                      output_on: bool | None = None) -> dict:
    """Set the common analog parameters of one channel. Leave any argument
    out to leave that setting unchanged.

    sample_rate: DAC clock in samples/s (e.g. 2.5e9). Channels 1-2 and 3-4 each share
                 one DAC chip; above 2.5 GS/s a chip drives only one of its two channels.
                 Changing the clock moves the frequency of a waveform already playing.
    amplitude_vpp: peak-to-peak output voltage.
    offset_v: DC offset.
    output_on: True/False to switch the output.
    """
    _guard_write()
    p = _inst()
    with p.lock:
        p.write(f":INST:CHAN {channel}")
        if sample_rate is not None:
            p.write(f":FREQ:RAST {sample_rate:.12g}")
        if amplitude_vpp is not None:
            p.write(f":SOUR:VOLT {amplitude_vpp}")
        if offset_v is not None:
            p.write(f":SOUR:VOLT:OFFS {offset_v}")
        if output_on is not None:
            p.write(f":OUTP {'ON' if output_on else 'OFF'}")
    return {"channel": channel, "errors": _errors(), **channel_status(channel)}


@mcp.tool()
def channel_status(channel: int) -> dict:
    """Read back mode (DIR = direct, DUC = IQ), sample rate, interpolation, NCO frequency,
    amplitude, offset, output state and the playing segment for one channel."""
    p = _inst()
    out = {}
    with p.lock:
        p.write(f":INST:CHAN {channel}")
        for label, q in (("mode", ":SOUR:MODE?"), ("sample_rate", ":FREQ:RAST?"),
                         ("interpolation", ":SOUR:INT?"), ("nco_hz", ":SOUR:NCO:CFR1?"),
                         ("amplitude_vpp", ":SOUR:VOLT?"), ("offset_v", ":SOUR:VOLT:OFFS?"),
                         ("output", ":OUTP?"), ("segment", ":FUNC:MODE:SEGM?")):
            try:
                out[label] = p.query(q)
            except Exception as e:  # noqa: BLE001
                out[label] = f"unavailable ({e})"
    _errors()
    return out


@mcp.tool()
def output(channel: int, on: bool) -> dict:
    """Switch a channel's output on or off."""
    _guard_write()
    p = _inst()
    with p.lock:
        p.write(f":INST:CHAN {channel}")
        p.write(f":OUTP {'ON' if on else 'OFF'}")
    return {"channel": channel, "output": "ON" if on else "OFF", "errors": _errors()}


# --------------------------------------------------------------------------
# Tools: direct-mode waveforms (every sample straight to the DAC)
# --------------------------------------------------------------------------
def _set_level(channel: int, amplitude_vpp: float | None, offset_v: float | None) -> None:
    p = _inst()
    with p.lock:
        p.write(f":INST:CHAN {channel}")
        if amplitude_vpp is not None:
            p.write(f":SOUR:VOLT {amplitude_vpp}")
        if offset_v is not None:
            p.write(f":SOUR:VOLT:OFFS {offset_v}")


@mcp.tool()
def generate_waveform(channel: int, shape: str, frequency_hz: float,
                      sample_rate: float, amplitude_vpp: float = 0.5,
                      offset_v: float = 0.0, segment: int | None = None,
                      duty_cycle: float = 0.5, output_on: bool = True,
                      impairments: dict | None = None) -> dict:
    """Compute a standard waveform, download it and play it in direct mode
    (every sample straight to the DAC: no IQ, no NCO).

    shape: sine, square, pulse (uses duty_cycle 0..1), triangle, ramp (sawtooth), dc,
           noise, sinc, gaussian, exponential.
    sample_rate: DAC clock, 0.1 to 9 GS/s. Keep frequency_hz below about 0.4 x sample_rate.
    frequency_hz is matched as closely as possible with a whole number of cycles in the
    segment (so it loops without a glitch). The actual frequency is returned -- report it
    to the user if it differs.
    impairments (optional): {"snr_db": 30} adds noise; {"spur_freq_hz": 150e6,
    "spur_dbc": -40} adds a spur.
    """
    _guard_write()
    name = shape.lower()
    if name not in SHAPES:
        raise ValueError(f"unknown shape '{shape}'; use one of {', '.join(SHAPES)}")
    if frequency_hz > sample_rate / 2:
        raise ValueError(f"{frequency_hz:g} Hz is above Nyquist ({sample_rate / 2:g} Hz)")
    p = _inst()
    plan = afg.plan_for(frequency_hz, sample_rate)
    if name == "dc":
        info = afg.play_samples(p, channel, np.zeros(plan.length), sample_rate,
                                segment=segment, output=False)
        info["freq"] = 0.0
    else:
        drv, params = name, {}
        if name == "pulse":
            drv, params = "square", {"duty": 100 * duty_cycle}
        elif name in ("ramp", "sawtooth"):
            drv, params = "ramp", {"rise": 100, "fall": 0}
        info = afg.play(p, channel, drv, sample_rate, plan.length, plan.cycles, params=params,
                        segment=segment, output=False, impairments=impairments)
    _set_level(channel, amplitude_vpp, offset_v)
    if output_on:
        output(channel, True)
    S.last_rf = {}
    return {"channel": channel, "shape": name, "requested_hz": frequency_hz,
            "actual_hz": info["freq"], "cycles_in_segment": plan.cycles,
            "samples": info["length"], "dac_bits": info["dac_bits"],
            "segment": info["segment"],
            "impairments_applied": info.get("impairments_applied", {}), "errors": _errors()}


@mcp.tool()
def upload_waveform_file(channel: int, path: str, sample_rate: float,
                         segment: int | None = None, amplitude_vpp: float = 0.5,
                         normalize: bool = True, output_on: bool = True) -> dict:
    """Load samples from a file and play them as an arbitrary waveform in direct mode.

    path: .npy file, or a text/CSV file with one sample per line (first
    column used). Values should be -1..+1; set normalize=True to scale
    any range to full scale. The segment is padded to a legal length
    (a multiple of 64 samples, at least 1024), repeating the last value.
    """
    _guard_write()
    fp = Path(path).expanduser()
    if fp.suffix == ".npy":
        x = np.load(fp).astype(float).ravel()
    else:
        x = np.loadtxt(fp, delimiter="," if fp.suffix == ".csv" else None, ndmin=2)[:, 0]
    if normalize and np.ptp(x) > 0:
        x = 2 * (x - x.min()) / np.ptp(x) - 1
    n = max(1024, math.ceil(len(x) / 64) * 64)
    if n != len(x):
        x = np.concatenate([x, np.full(n - len(x), x[-1] if len(x) else 0.0)])
    info = afg.play_samples(_inst(), channel, x, sample_rate, segment=segment, output=False)
    _set_level(channel, amplitude_vpp, None)
    if output_on:
        output(channel, True)
    S.last_rf = {}
    return {"channel": channel, "file": str(fp), "samples": info["length"],
            "dac_bits": info["dac_bits"], "segment": info["segment"],
            "playback_period_s": len(x) / sample_rate, "errors": _errors()}


@mcp.tool()
def delete_all_segments(channel: int) -> dict:
    """Delete every waveform segment defined for a channel's memory."""
    _guard_write()
    p = _inst()
    with p.lock:
        p.write(f":INST:CHAN {channel}")
        p.write(":TRAC:DEL:ALL")
    return {"channel": channel, "errors": _errors()}


@mcp.tool()
def plan_waveform(frequency_hz: float, sample_rate: float) -> dict:
    """Preview (without touching the instrument) the segment length, cycle
    count and exact frequency generate_waveform would produce."""
    pl = afg.plan_for(frequency_hz, sample_rate)
    return {"segment_length": pl.length, "cycles": pl.cycles, "actual_hz": pl.frequency,
            "error_ppm": pl.ppm}


# --------------------------------------------------------------------------
# Tools: RF / IQ signals (through the digital up-converter)
# --------------------------------------------------------------------------
@mcp.tool()
def play_rf_signal(channel: int, signal: str, center_freq_hz: float,
                   iq_rate: float = 1.125e9, interpolation: int = 8,
                   symbol_rate: float = 20e6, filter: str = "RRC", alpha: float = 0.35,
                   mod_freq: float = 1e6, am_depth: float = 50.0, fm_deviation: float = 1e6,
                   pm_deviation_deg: float = 90.0, spacing: float = 1e6, offset_hz: float = 0.0,
                   pulse_width: float = 1e-6, pri: float = 10e-6, chirp_bw: float = 0.0,
                   pulse_shape: str = "Rectangular", amplitude_vpp: float | None = None,
                   impairments: dict | None = None, output_on: bool = True) -> dict:
    """Play a modulated or RF signal at a carrier, through the IQ up-converter (DUC):
    the baseband is interpolated (2, 4 or 8) and the NCO shifts it to center_freq_hz.

    signal: Tone, Two-tone, AM, FM, PM, QPSK, 8QAM, 16QAM, 32QAM, 64QAM, 128QAM or Pulse.
    iq_rate: baseband rate, at most 2.5 GS/s; the DAC clock is iq_rate x interpolation,
             at most 9 GS/s (default 1.125 GS/s x 8 = 9 GS/s). The signal must fit inside iq_rate.
    QAM: symbol_rate, filter (RRC, RC, Gaussian, None), alpha (roll-off).
    AM/FM/PM: mod_freq, am_depth (%), fm_deviation (Hz), pm_deviation_deg.
    Tone/Two-tone: offset_hz from the carrier, spacing between the two tones.
    Pulse: pulse_width, pri, chirp_bw (0 = no chirp), pulse_shape (Rectangular, Gaussian).
    impairments (optional): any of snr_db, gain_imbalance_db, quadrature_error_deg,
    iq_offset_dbc, freq_offset_hz, phase_noise_deg_rms.
    Afterwards measure_rf can measure it back (cable TX to RX first).
    """
    _guard_write()
    if signal not in SIGNALS:
        raise ValueError(f"unknown signal '{signal}'; use one of {', '.join(SIGNALS)}")
    w = build_signal(signal, iq_rate, offset=offset_hz, mod_freq=mod_freq, am_depth=am_depth,
                     fm_deviation=fm_deviation, pm_deviation_deg=pm_deviation_deg,
                     spacing=spacing, symbol_rate=symbol_rate, filter=filter, alpha=alpha,
                     pulse_width=pulse_width, pri=pri, chirp_bw=chirp_bw,
                     pulse_shape=pulse_shape)
    imp = Impairments.from_dict(impairments, allowed=IQ_KEYS)
    if imp.as_dict():
        w = impair_waveform(w, imp)
    info = VSG(_inst()).play(w, channel=channel, cf=center_freq_hz, interpolation=interpolation,
                             output=False)
    if amplitude_vpp is not None:
        _set_level(channel, amplitude_vpp, None)
    if output_on:
        output(channel, True)
    S.last_rf = {"channel": channel, "signal": signal, "center_freq_hz": center_freq_hz,
                 "symbol_rate": symbol_rate, "filter": filter, "alpha": alpha,
                 "mod_freq": mod_freq, "pri": pri, "symbols": w.symbols}
    return {"channel": channel, "signal": signal, "center_freq_hz": center_freq_hz,
            "iq_rate": iq_rate, "dac_rate": info["dac_rate"], "iq_samples": info["iq_pairs"],
            "loop_period_s": info["iq_pairs"] / iq_rate,
            "impairments": w.extra.get("impairments", {}), "errors": _errors()}


@mcp.tool()
def measure_rf(rx_channel: int = 1, center_freq_hz: float | None = None,
               signal: str | None = None, symbol_rate: float | None = None,
               filter: str | None = None, alpha: float | None = None,
               adc_rate: float = 2.25e9) -> dict:
    """Capture an RX input through the digital down-converter (IQ, about 140 MHz wide at
    2.25 GS/s) and measure it. With no arguments it measures what play_rf_signal last
    played: same centre frequency, signal type and symbol rate.

    signal: QPSK..128QAM -> EVM, MER, frequency error, IQ offset/imbalance;
            AM/FM/PM/Tone/Two-tone -> depth, deviation, rate, carrier offset, IMD3;
            Pulse -> width, PRI, duty, rise/fall time, chirp bandwidth.
    The RX input must be cabled to the TX output (with an attenuator on real hardware).
    """
    last = S.last_rf
    cf = center_freq_hz if center_freq_hz is not None else last.get("center_freq_hz")
    kind = signal or last.get("signal")
    if cf is None or kind is None:
        raise ValueError("give center_freq_hz and signal, or play_rf_signal first")
    sr = symbol_rate or last.get("symbol_rate") or 20e6
    flt = filter or last.get("filter") or "RRC"
    a = alpha if alpha is not None else last.get("alpha", 0.35)
    if kind in MODULATIONS:
        length = record_length_for_symbols(sr, adc_rate)
    elif kind == "Pulse":
        length = record_length_for(last.get("pri") or 10e-6, adc_rate)
    else:
        length = record_length_for(1 / (last.get("mod_freq") or 1e6), adc_rate, periods=10)
    rx = IQReceiver(_inst())
    rx.configure(channel=rx_channel, cf=cf, adc_rate=adc_rate, length=length)
    iq = rx.acquire_iq()
    if kind in MODULATIONS:
        same = last.get("signal") == kind and last.get("symbol_rate") == sr
        r = analyze(iq, rx.iq_rate, kind, sr, flt, a,
                    ref_symbols=last.get("symbols") if same else None)
    elif kind == "Pulse":
        r = analyze_pulse(iq, rx.iq_rate)
    else:
        r = analyze_analog(iq, rx.iq_rate, kind)
    return {"rx_channel": rx_channel, "center_freq_hz": cf, "signal": kind,
            "iq_rate": rx.iq_rate, "samples": int(iq.size),
            "metrics": {k: _clean(v) for k, v in r.metrics.items()}, "errors": _errors()}


@mcp.tool()
def capture_spectrum(rx_channel: int = 1, sample_rate: float = 5.4e9, length: int = 19200,
                     peaks: int = 5, input_range: str = "HIGH") -> dict:
    """Capture real samples from an RX input with the 12-bit ADC (up to 5.4 GS/s, so
    0 to 2.7 GHz) and return the strongest spectral peaks in dBFS, plus the signal's
    peak-to-peak level. Use to check a direct-mode waveform's frequency and spurs.
    Signals above Nyquist fold back (a DAC image at 8 GHz shows near 2.6 GHz).
    """
    dig = Digitizer(_inst())
    dig.configure(ScopeSettings(channel=rx_channel, sample_rate=sample_rate, length=length,
                                range=input_range))
    codes = dig.acquire()
    rate = float(getattr(dig, "actual_rate", sample_rate))
    f, db = spectrum_dbfs(codes, rate)
    db = db.copy()
    db[: max(3, len(db) // 1000)] = -np.inf                  # ignore DC
    out, guard = [], max(3, len(db) // 500)
    for _ in range(peaks):
        i = int(np.argmax(db))
        if not np.isfinite(db[i]):
            break
        out.append({"freq_hz": float(f[i]), "level_dbfs": float(db[i])})
        db[max(0, i - guard): i + guard + 1] = -np.inf
    x = (codes.astype(float) - ADC_MID) / ADC_MID
    return {"rx_channel": rx_channel, "sample_rate": rate, "samples": int(codes.size),
            "resolution_hz": rate / codes.size, "peaks": out,
            "peak_to_peak_fs": float(np.ptp(x)), "errors": _errors()}


def main() -> None:
    backend = os.environ.get("PROTEUS_BACKEND", "sim")
    try:
        connect(backend=backend,
                host=os.environ.get("PROTEUS_HOST", ""),
                port=int(os.environ.get("PROTEUS_PORT", "5025")),
                resource=os.environ.get("PROTEUS_RESOURCE", ""),
                slot=int(os.environ["PROTEUS_SLOT"]) if "PROTEUS_SLOT" in os.environ else None)
    except Exception:  # noqa: BLE001
        # Don't crash on startup if the instrument is off; Claude can call connect later.
        S.p = None
    mcp.run()


if __name__ == "__main__":
    main()
