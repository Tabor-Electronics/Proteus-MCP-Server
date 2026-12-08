"""
server.py -- the MCP server. Each @mcp.tool() function becomes a tool that
Claude can call. Claude reads the docstring to decide when and how to use it,
so the docstrings are written for Claude as much as for people.

Run it directly (`python -m proteus_mcp.server`) and it speaks MCP over
stdin/stdout, which is how Claude Desktop launches local servers.

Startup connection is set with environment variables (all optional):
    PROTEUS_BACKEND   socket | visa | dll | sim     (default: sim)
    PROTEUS_HOST      IP address for socket backend
    PROTEUS_PORT      default 5025
    PROTEUS_RESOURCE  VISA string, e.g. TCPIP::192.168.1.50::5025::SOCKET
    PROTEUS_SLOT      PXI slot id for dll backend
    PROTEUS_READONLY  1 = refuse anything that changes instrument state
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # SDK 1.x called the same class FastMCP
    from mcp.server.fastmcp import FastMCP as _Server

from . import waveforms as wf
from .transports import (DllTransport, SimTransport, SocketTransport,
                         Transport, VisaTransport)

mcp = _Server(
    "tabor-proteus",
    instructions=(
        "Controls a Tabor Electronics Proteus arbitrary waveform generator. "
        "Call connect first. Prefer generate_waveform/configure_channel; fall "
        "back to scpi_write/scpi_query for anything else. Always report any "
        "SCPI errors returned, and turn outputs off when asked to stop."
    ),
)


# --------------------------------------------------------------------------
# Connection state (one instrument per server process)
# --------------------------------------------------------------------------
class Session:
    t: Transport | None = None
    dac_bits: int = 16
    channels: int = 0
    idn: str = ""


S = Session()
READONLY = os.environ.get("PROTEUS_READONLY", "0") == "1"


def _open(backend: str, host: str = "", port: int = 5025,
          resource: str = "", slot: int | None = None) -> Transport:
    backend = backend.lower()
    if backend == "socket":
        if not host:
            raise ValueError("socket backend needs host (instrument IP)")
        return SocketTransport(host, port)
    if backend == "visa":
        return VisaTransport(resource or f"TCPIP::{host}::{port}::SOCKET")
    if backend == "dll":
        return DllTransport(slot)
    if backend == "sim":
        return SimTransport()
    raise ValueError(f"unknown backend '{backend}' (socket, visa, dll, sim)")


def _inst() -> Transport:
    if S.t is None:
        raise RuntimeError("Not connected. Call the connect tool first.")
    return S.t


def _guard_write() -> None:
    if READONLY:
        raise PermissionError("Server is in read-only mode (PROTEUS_READONLY=1)")


def _errors() -> list[str]:
    """Drain the instrument error queue. Proteus answers '0, "No error"' when empty."""
    out = []
    for _ in range(20):
        e = _inst().query(":SYST:ERR?")
        if e.startswith("0") or e.startswith("+0"):
            break
        out.append(e)
    return out


def _discover() -> None:
    """Ask the instrument what it is: ID, DAC resolution, channel count."""
    t = _inst()
    S.idn = t.query("*IDN?")
    try:
        # Tabor convention: 'M0' -> 16-bit DAC mode, anything else -> 8-bit
        S.dac_bits = 16 if t.query(":SYST:INF:DAC?").strip() == "M0" else 8
    except Exception:
        S.dac_bits = 16
    try:
        S.channels = int(float(t.query(":INST:CHAN? MAX")))
    except Exception:
        S.channels = 0
    _errors()  # clear anything the probing left behind


# --------------------------------------------------------------------------
# Tools: connection
# --------------------------------------------------------------------------
@mcp.tool()
def connect(backend: str = "sim", host: str = "", port: int = 5025,
            resource: str = "", slot: int | None = None) -> dict:
    """Connect to a Tabor Proteus AWG.

    backend: 'socket' (LAN, needs host), 'visa' (resource string or host),
             'dll' (Tabor TEProteus.dll, PXI; optional slot), or
             'sim' (simulator, no hardware).
    Returns the *IDN? string, DAC resolution and channel count.
    """
    if S.t is not None:
        S.t.close()
    S.t = _open(backend, host, port, resource, slot)
    _discover()
    return {"connected_via": S.t.description, "idn": S.idn,
            "dac_bits": S.dac_bits, "channels": S.channels, "readonly": READONLY}


@mcp.tool()
def disconnect() -> str:
    """Close the connection to the instrument."""
    if S.t is not None:
        S.t.close()
        S.t = None
    return "disconnected"


@mcp.tool()
def instrument_info() -> dict:
    """Return identity, model, DAC resolution, channel count and options."""
    t = _inst()
    info = {"idn": S.idn, "dac_bits": S.dac_bits, "channels": S.channels}
    for label, q in (("model", ":SYST:INF:MOD?"), ("options", "*OPT?")):
        try:
            info[label] = t.query(q)
        except Exception as e:  # not every firmware answers every query
            info[label] = f"unavailable ({e})"
    _errors()
    return info


# --------------------------------------------------------------------------
# Tools: raw SCPI (the escape hatch for everything not wrapped below)
# --------------------------------------------------------------------------
@mcp.tool()
def scpi_write(command: str) -> dict:
    """Send one SCPI command (no response expected), then report any errors.
    Use for settings not covered by other tools. Example: ':SOUR:FREQ 2.5e9'."""
    _guard_write()
    _inst().write(command)
    return {"sent": command, "errors": _errors()}


@mcp.tool()
def scpi_query(command: str) -> dict:
    """Send one SCPI query (ending in '?') and return the response.
    Example: ':SOUR:VOLT?' or '*IDN?'."""
    if not command.strip().endswith("?") and "?" not in command:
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
    t = _inst()
    t.write("*CLS")
    t.write("*RST")
    t.query("*OPC?")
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

    sample_rate: DAC clock in samples/s (e.g. 2.5e9). Note on Proteus the
                 sample clock is shared by channel pairs.
    amplitude_vpp: peak-to-peak output voltage.
    offset_v: DC offset.
    output_on: True/False to switch the output.
    """
    _guard_write()
    t = _inst()
    t.write(f":INST:CHAN {channel}")
    if sample_rate is not None:
        t.write(f":FREQ:RAST {sample_rate}")
    if amplitude_vpp is not None:
        t.write(f":SOUR:VOLT {amplitude_vpp}")
    if offset_v is not None:
        t.write(f":SOUR:VOLT:OFFS {offset_v}")
    if output_on is not None:
        t.write(f":OUTP {'ON' if output_on else 'OFF'}")
    return {"channel": channel, "errors": _errors(), **channel_status(channel)}


@mcp.tool()
def channel_status(channel: int) -> dict:
    """Read back sample rate, amplitude, offset, output state and the
    selected segment for one channel."""
    t = _inst()
    t.write(f":INST:CHAN {channel}")
    out = {}
    for label, q in (("sample_rate", ":FREQ:RAST?"), ("amplitude_vpp", ":SOUR:VOLT?"),
                     ("offset_v", ":SOUR:VOLT:OFFS?"), ("output", ":OUTP?"),
                     ("segment", ":SOUR:FUNC:MODE:SEGM?")):
        try:
            out[label] = t.query(q)
        except Exception as e:
            out[label] = f"unavailable ({e})"
    return out


@mcp.tool()
def output(channel: int, on: bool) -> dict:
    """Switch a channel's output on or off."""
    _guard_write()
    _inst().write(f":INST:CHAN {channel}")
    _inst().write(f":OUTP {'ON' if on else 'OFF'}")
    return {"channel": channel, "output": "ON" if on else "OFF", "errors": _errors()}


# --------------------------------------------------------------------------
# Tools: waveforms
# --------------------------------------------------------------------------
def _download(channel: int, segment: int, samples: np.ndarray) -> dict:
    """Define a segment, push the samples, and make it the playing segment."""
    t = _inst()
    data = wf.to_dac_bytes(samples, S.dac_bits)
    t.write(f":INST:CHAN {channel}")
    t.write(f":TRAC:DEF {segment},{len(samples)}")
    t.write(f":TRAC:SEL {segment}")
    t.write_binary(":TRAC:DATA 0,", data)
    t.query("*OPC?")  # wait until the download has landed
    t.write(f":SOUR:FUNC:MODE:SEGM {segment}")
    return {"segment": segment, "samples": len(samples), "bytes": len(data)}


@mcp.tool()
def generate_waveform(channel: int, shape: str, frequency_hz: float,
                      sample_rate: float, amplitude_vpp: float = 0.5,
                      offset_v: float = 0.0, segment: int = 1,
                      duty_cycle: float = 0.5, output_on: bool = True) -> dict:
    """Compute a standard waveform, download it into a segment and play it.

    shape: sine, square, pulse (uses duty_cycle), triangle, ramp, dc, noise.
    frequency_hz is matched as closely as possible while keeping a whole
    number of cycles in the segment (so it loops without a glitch). The
    actual frequency is returned -- report it to the user if it differs.
    """
    _guard_write()
    plan = wf.plan_segment(frequency_hz, sample_rate)
    samples = wf.shape(shape, plan.length, plan.cycles, duty=duty_cycle)
    t = _inst()
    t.write(f":INST:CHAN {channel}")
    t.write(f":FREQ:RAST {sample_rate}")
    result = _download(channel, segment, samples)
    t.write(f":SOUR:VOLT {amplitude_vpp}")
    t.write(f":SOUR:VOLT:OFFS {offset_v}")
    if output_on:
        t.write(":OUTP ON")
    return {"channel": channel, "shape": shape, "requested_hz": frequency_hz,
            "actual_hz": plan.actual_freq, "cycles_in_segment": plan.cycles,
            **result, "errors": _errors()}


@mcp.tool()
def upload_waveform_file(channel: int, path: str, sample_rate: float,
                         segment: int = 1, amplitude_vpp: float = 0.5,
                         normalize: bool = True, output_on: bool = True) -> dict:
    """Load samples from a file and play them as an arbitrary waveform.

    path: .npy file, or a text/CSV file with one sample per line (first
    column used). Values should be -1..+1; set normalize=True to scale
    any range to full scale. The segment is padded to a legal length.
    """
    _guard_write()
    p = Path(path).expanduser()
    if p.suffix == ".npy":
        x = np.load(p).astype(float).ravel()
    else:
        x = np.loadtxt(p, delimiter="," if p.suffix == ".csv" else None, ndmin=2)[:, 0]
    if normalize and np.ptp(x) > 0:
        x = 2 * (x - x.min()) / np.ptp(x) - 1
    x = wf.pad_to_granularity(x)
    t = _inst()
    t.write(f":INST:CHAN {channel}")
    t.write(f":FREQ:RAST {sample_rate}")
    result = _download(channel, segment, x)
    t.write(f":SOUR:VOLT {amplitude_vpp}")
    if output_on:
        t.write(":OUTP ON")
    return {"channel": channel, "file": str(p),
            "playback_period_s": len(x) / sample_rate, **result, "errors": _errors()}


@mcp.tool()
def delete_all_segments(channel: int) -> dict:
    """Delete every waveform segment defined for a channel's memory."""
    _guard_write()
    _inst().write(f":INST:CHAN {channel}")
    _inst().write(":TRAC:DEL:ALL")
    return {"channel": channel, "errors": _errors()}


@mcp.tool()
def plan_waveform(frequency_hz: float, sample_rate: float) -> dict:
    """Preview (without touching the instrument) the segment length, cycle
    count and exact frequency generate_waveform would produce."""
    p = wf.plan_segment(frequency_hz, sample_rate)
    return {"segment_length": p.length, "cycles": p.cycles,
            "actual_hz": p.actual_freq,
            "error_ppm": (p.actual_freq - frequency_hz) / frequency_hz * 1e6}


def main() -> None:
    backend = os.environ.get("PROTEUS_BACKEND", "sim")
    try:
        connect(backend=backend,
                host=os.environ.get("PROTEUS_HOST", ""),
                port=int(os.environ.get("PROTEUS_PORT", "5025")),
                resource=os.environ.get("PROTEUS_RESOURCE", ""),
                slot=int(os.environ["PROTEUS_SLOT"]) if "PROTEUS_SLOT" in os.environ else None)
    except Exception:
        # Don't crash on startup if the instrument is off; Claude can call connect later.
        S.t = None
    mcp.run()


if __name__ == "__main__":
    main()
