"""
transports.py -- the "wire" between the MCP server and a Tabor Proteus.

Every way of talking to a Proteus boils down to three operations:

    write(cmd)                 send a SCPI command, expect no answer
    query(cmd) -> str          send a SCPI command, read back one text line
    write_binary(cmd, data)    send a SCPI header followed by raw bytes
                               (used for waveform downloads, :TRAC:DATA)

Each class below implements those three operations a different way:

    SocketTransport   - plain TCP socket to port 5025 (LAN). No extra
                        drivers needed. Good default for desktop units.
    VisaTransport     - PyVISA, for people who already use NI-VISA/Keysight IO.
    DllTransport      - Tabor's own TEProteus.dll through the 'teproteus'
                        Python wrapper (PXI chassis / the path WDS uses).
                        The DLL itself is untouched; we only call it.
    SimTransport      - no hardware. Logs every command and returns
                        plausible answers. Handy for demos and testing.
"""

from __future__ import annotations

import socket
import time
from abc import ABC, abstractmethod


def ieee_block(data: bytes) -> bytes:
    """Wrap raw bytes in an IEEE-488.2 definite-length block: #<n><len><data>.

    Example: 4000 bytes -> b'#44000' + data
    ('4' = how many digits follow, '4000' = byte count).
    """
    length = str(len(data)).encode()
    return b"#" + str(len(length)).encode() + length + data


class Transport(ABC):
    """Common interface. The server only ever calls these methods."""

    description = "transport"

    @abstractmethod
    def write(self, cmd: str) -> None: ...

    @abstractmethod
    def query(self, cmd: str) -> str: ...

    @abstractmethod
    def write_binary(self, cmd: str, data: bytes) -> None: ...

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------
# 1. Raw TCP socket (SCPI-RAW on port 5025)
# --------------------------------------------------------------------------
class SocketTransport(Transport):
    def __init__(self, host: str, port: int = 5025, timeout: float = 10.0):
        self.description = f"TCP socket {host}:{port}"
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = b""

    def _send(self, payload: bytes) -> None:
        self.sock.sendall(payload)

    def _readline(self) -> str:
        while b"\n" not in self._buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("Instrument closed the connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode(errors="replace").strip()

    def write(self, cmd: str) -> None:
        self._send(cmd.encode() + b"\n")

    def query(self, cmd: str) -> str:
        self.write(cmd)
        return self._readline()

    def write_binary(self, cmd: str, data: bytes) -> None:
        self._send(cmd.encode() + ieee_block(data) + b"\n")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# --------------------------------------------------------------------------
# 2. PyVISA (optional dependency)
# --------------------------------------------------------------------------
class VisaTransport(Transport):
    def __init__(self, resource: str, timeout_ms: int = 10000):
        import pyvisa  # imported here so pyvisa stays optional

        self.description = f"VISA {resource}"
        self.rm = pyvisa.ResourceManager()
        self.inst = self.rm.open_resource(resource)
        self.inst.timeout = timeout_ms
        self.inst.read_termination = "\n"
        self.inst.write_termination = "\n"

    def write(self, cmd: str) -> None:
        self.inst.write(cmd)

    def query(self, cmd: str) -> str:
        return self.inst.query(cmd).strip()

    def write_binary(self, cmd: str, data: bytes) -> None:
        # write_raw lets us send the header + IEEE block in one transfer
        self.inst.write_raw(cmd.encode() + ieee_block(data) + b"\n")

    def close(self) -> None:
        try:
            self.inst.close()
            self.rm.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# 3. Tabor TEProteus.dll via the 'teproteus' wrapper (Windows, PXI)
# --------------------------------------------------------------------------
class DllTransport(Transport):
    """Uses Tabor's own admin/instrument objects. The wrapper builds the
    binary block itself, so write_binary passes a numpy array straight in."""

    def __init__(self, slot_id: int | None = None):
        from teproteus import TEProteusAdmin  # ships with Tabor's software

        self.admin = TEProteusAdmin()
        self.admin.open_inst_admin()
        slots = list(self.admin.get_slot_ids())
        if not slots:
            raise RuntimeError("TEProteus.dll found no Proteus modules")
        sid = slot_id if slot_id is not None else slots[0]
        self.inst = self.admin.open_instrument(slot_id=sid)
        self.description = f"TEProteus.dll slot {sid} (available: {slots})"

    def write(self, cmd: str) -> None:
        self.inst.send_scpi_cmd(cmd)

    def query(self, cmd: str) -> str:
        return str(self.inst.send_scpi_query(cmd)).strip()

    def write_binary(self, cmd: str, data: bytes) -> None:
        import numpy as np

        self.inst.write_binary_data(cmd, np.frombuffer(data, dtype=np.uint8))

    def close(self) -> None:
        try:
            self.admin.close_inst_admin()
        except Exception:
            pass


# --------------------------------------------------------------------------
# 4. Simulator -- no hardware needed
# --------------------------------------------------------------------------
class SimTransport(Transport):
    """Remembers settings you send and echoes them back on query, so the
    whole tool chain can be exercised (or demoed on video) with no instrument."""

    description = "simulator (no hardware)"

    def __init__(self, model: str = "P2584M", channels: int = 4, dac_bits: int = 16):
        self.model, self.channels, self.dac_bits = model, channels, dac_bits
        self.log: list[str] = []
        self.channel = "1"
        self.state: dict[tuple[str, str], str] = {}
        self.errors: list[str] = []

    @staticmethod
    def _key(cmd: str) -> str:
        """':SOUR:VOLT 0.5' -> 'SOUR:VOLT'  (normalised header)"""
        return cmd.split()[0].upper().lstrip(":").rstrip("?")

    def write(self, cmd: str) -> None:
        self.log.append(cmd)
        parts = cmd.split(maxsplit=1)
        key = self._key(cmd)
        if key in ("INST:CHAN", "INST"):
            self.channel = parts[1].strip() if len(parts) > 1 else "1"
        elif key == "*RST":
            self.state.clear()
        elif len(parts) > 1:
            self.state[(self.channel, key)] = parts[1].strip()

    def query(self, cmd: str) -> str:
        self.log.append(cmd)
        key = self._key(cmd)
        if key == "*IDN":
            return f"Tabor Electronics,{self.model},000000000,1.0.0 (simulated)"
        if key == "*OPC":
            return "1"
        if key in ("SYST:ERR", "SYSTEM:ERROR"):
            return self.errors.pop(0) if self.errors else '0, "No error"'
        if key in ("SYST:INF:DAC",):
            return "M0" if self.dac_bits == 16 else "M1"
        if key in ("SYST:INF:MOD", "SYST:INF:MODEL"):
            return self.model
        if key in ("INST:CHAN", "INST") and "MAX" in cmd.upper():
            return str(self.channels)
        if key in ("INST:CHAN", "INST"):
            return self.channel
        return self.state.get((self.channel, key), "0")

    def write_binary(self, cmd: str, data: bytes) -> None:
        self.log.append(f"{cmd}<{len(data)} bytes>")
        time.sleep(0)  # placeholder for transfer time
