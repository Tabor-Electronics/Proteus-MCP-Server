# tabor-proteus MCP server

An [MCP](https://modelcontextprotocol.io) server that lets Claude (or any MCP
client) drive a Tabor Electronics **Proteus** AWG / AWT: connect, set up channels,
play waveforms and RF signals, measure them back, and send any SCPI command.

All instrument work goes through [proteus-driver](https://github.com/Tabor-Electronics/proteus-driver)
([docs](https://tabor-electronics.github.io/proteus-driver/)), the shared Proteus driver also used by
Proteus Studio and gr-proteus. So the tools use the command sequences proven on hardware: the
right DAC sample size for the model, interpolation switched off in direct mode, and the error
queue checked after every command.

## Files

| File | What it does |
|---|---|
| `proteus_mcp/server.py` | The MCP tools Claude sees. Each docstring is what Claude reads to decide how to use the tool. |
| `tests/test_sim.py` | Runs every tool against the driver's simulator, which loops TX back to RX, so what is played is also measured. No hardware needed. |

## Tools

| Area | Tools |
|---|---|
| Connection | `connect`, `disconnect`, `find_instruments`, `instrument_info`, `reset` |
| Channels | `configure_channel`, `channel_status`, `output` |
| Direct-mode waveforms (straight to the DAC, up to 9 GS/s) | `generate_waveform` (sine, square, pulse, triangle, ramp, dc, noise, sinc, gaussian, exponential, with optional noise or spur), `upload_waveform_file` (.npy / .csv / .txt), `plan_waveform`, `delete_all_segments` |
| RF signals (through the IQ up-converter, to a carrier) | `play_rf_signal`: tones, AM/FM/PM, QPSK to 128QAM, radar pulses and chirps, with optional impairments (noise, IQ imbalance, offsets, phase noise) |
| Measurement (cable TX to RX) | `measure_rf`: EVM, MER, frequency error, IQ imbalance; AM depth, FM deviation; pulse width, PRI. `capture_spectrum`: real samples up to 5.4 GS/s, strongest peaks in dBFS |
| Anything else | `scpi_write`, `scpi_query`, `get_errors` |

Try: *"Play a 64QAM at 3 GHz, 10 MS/s, add 25 dB SNR, and measure the EVM."*

## Install (Anaconda)

The server runs on proteus-driver, which is installed first.

**To use it**, install both straight from GitHub. In an Anaconda Prompt:

```
conda create -n proteus-mcp python=3.12 -y
conda activate proteus-mcp
pip install "proteus-driver[lan] @ git+https://github.com/Tabor-Electronics/proteus-driver"
pip install "proteus-mcp @ git+https://github.com/Tabor-Electronics/Proteus-MCP-Server"
where python
```

`where python` shows the path to put in Claude Desktop's config (below).

**To change the code**, clone both side by side and use the environment file:

```
cd %USERPROFILE%\PycharmProjects
git clone https://github.com/Tabor-Electronics/proteus-driver.git
git clone https://github.com/Tabor-Electronics/Proteus-MCP-Server.git
cd Proteus-MCP-Server
conda env create -f environment.yml
conda activate proteus-mcp
pytest
```

After `git pull` in a cloned repo, nothing needs reinstalling: editable installs (`-e`) run
the code in place. The one exception is a change of version number in `pyproject.toml`: then run
`pip install -e .` in that repo again so pip sees the new version.

The packages aren't on PyPI yet, so a plain `pip install proteus-driver` doesn't work yet.
Publishing there (and then on conda-forge) is planned; these commands will get shorter then.

## Hook it into Claude Desktop

Copy `claude_desktop_config.example.json` into Claude Desktop's config
(Settings → Developer → Edit Config), fix the python path to your
`envs\proteus-mcp\python.exe` (`where python` inside the activated env shows it),
set the instrument IP, and restart Claude Desktop.

Backends (`PROTEUS_BACKEND`):

- `socket` — LAN, set `PROTEUS_HOST`. No extra drivers needed.
- `visa` — LAN too: set `PROTEUS_RESOURCE`, e.g. `TCPIP::192.168.1.50::5025::SOCKET`, or `PROTEUS_HOST`.
- `dll` — PXIe through Tabor's `TEPAdmin.dll` (installed with the Proteus driver), needs the
  driver's `dll` extra (`pip install -e ..\proteus-driver[dll]`). Optional `PROTEUS_SLOT`.
- `sim` — no hardware; TX channel N loops back to RX channel N. Good for demos.

`PROTEUS_READONLY=1` blocks every tool that changes what the outputs play. Queries and captures
(`measure_rf`, `capture_spectrum`) still work, so Claude can observe without touching the outputs.

## Hardware rules the tools follow

Direct mode up to 9 GS/s; IQ rate up to 2.5 GS/s with a DAC clock (IQ rate × X2/X4/X8) up to
9 GS/s; channels 1–2 and 3–4 share a DAC chip, and above 2.5 GS/s a chip drives only one of its
channels. The full list, each rule marked confirmed or still to confirm on hardware, is in the
driver's [hardware rules](https://tabor-electronics.github.io/proteus-driver/hardware-rules/).
