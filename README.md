# tabor-proteus MCP server

An [MCP](https://modelcontextprotocol.io) server that lets Claude (or any MCP
client) drive a Tabor Electronics **Proteus** AWG: connect, set up channels,
generate and download waveforms, and send any SCPI command.

> **Status: early preview.** Tested against the built-in simulator; validation
> on Proteus hardware is in progress. Please report issues.

## Files

| File | What it does |
|---|---|
| `proteus_mcp/transports.py` | The wire: TCP socket (port 5025), PyVISA, Tabor's `TEProteus.dll`, or a simulator. All four expose `write`, `query`, `write_binary`. |
| `proteus_mcp/waveforms.py` | Turns "10 MHz sine at 2.5 GS/s" into DAC codes: whole cycles per segment, 64-sample granularity, 8- or 16-bit packing. |
| `proteus_mcp/server.py` | The MCP tools Claude sees. Each docstring is what Claude reads to decide how to use the tool. |
| `tests/test_sim.py` | Runs everything against the simulator, no hardware. |

## Tools

`connect`, `disconnect`, `instrument_info`, `reset`,
`configure_channel`, `channel_status`, `output`,
`generate_waveform` (sine, square, pulse, triangle, ramp, dc, noise),
`upload_waveform_file` (.npy / .csv / .txt), `delete_all_segments`, `plan_waveform`,
`scpi_write`, `scpi_query`, `get_errors`.

Every state-changing tool reads `:SYST:ERR?` afterwards and returns any errors.

## Install (Anaconda)

```
conda env create -f environment.yml
conda activate proteus-mcp
pytest tests
```

## Hook it into Claude Desktop

Copy `claude_desktop_config.example.json` into Claude Desktop's config
(Settings → Developer → Edit Config), fix the python path to your
`envs\proteus-mcp\python.exe` (`where python` inside the activated env shows it),
set the instrument IP, and restart Claude Desktop.

Backends (`PROTEUS_BACKEND`):

- `socket` — LAN, set `PROTEUS_HOST`. No drivers needed.
- `visa` — set `PROTEUS_RESOURCE`, e.g. `TCPIP::192.168.1.50::5025::SOCKET`.
- `dll` — PXI through `TEProteus.dll`; needs Tabor's `teproteus` Python wrapper
  on the path. Optional `PROTEUS_SLOT`.
- `sim` — no hardware; good for demos.

`PROTEUS_READONLY=1` blocks every command that changes instrument state.

## Things to check on real hardware

- DAC mode is detected from `:SYST:INF:DAC?` (`M0` = 16-bit, else 8-bit).
- Segment granularity is set to 64 samples / 1024 minimum, which is safe across
  models; relax in `waveforms.py` if your model allows smaller.
- The `dll` backend follows the method names in Tabor's Python examples
  (`send_scpi_cmd`, `send_scpi_query`, `write_binary_data`); confirm against the
  wrapper version you have installed.
