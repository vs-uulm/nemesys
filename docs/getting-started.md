# Getting Started & Installation

This guide covers system requirements, Python environment setup, selecting protocol layers, analyzing unknown protocols without ground truth, and using `nemere` as a Python library.

---

## Requirements

- **Python >= 3.10** (managed via [`uv`](https://docs.astral.sh/uv/) and `pyproject.toml`; the legacy Netzob / Python 3.9 limitation no longer applies).
- **System packages** (Debian / Ubuntu / WSL):
  ```bash
  sudo apt-get install libpcap-dev
  ```
  (`libpcap-dev` is required by `pcapy-ng`.)
- **[tshark](https://www.wireshark.org/docs/man-pages/tshark.html) (optional — only for ground-truth validation / FMS):**
  - *NEMESYS, NEMEPCA, NEMETYL, and NEMEFTR can be used without `tshark` as long as validation against a real protocol dissector (in `nemere.validation`, e.g., FMS benchmarking) is NOT required.*
  - If you use ground-truth validation, install `tshark` (tested with versions 2.x–4.x; JSON dissection format compatibility may vary across versions — please report issues on GitHub) and add your user to the `wireshark` group:
    ```bash
    sudo gpasswd -a "$USER" wireshark
    ```

---

## Setup

From the repository root (Linux / WSL):

```bash
# Install dependencies into the managed virtual environment
uv sync

# Run any script through uv
uv run scripts/nemesys.py --help
```

---

## Selecting the Protocol Layer (`-l`)

Selecting the wrong protocol layer is one of the most common sources of usage errors when analyzing new traces. Use `-l <layer>` to choose which encapsulated layer of each packet to extract (defined in `nemere.core.pcap_importer`):

| `-l` Value | Constant | Meaning |
| --- | --- | --- |
| `-1` *(default)* | `TOP_LAYER` | Highest encapsulated / application-layer payload (above UDP/TCP/etc.) |
| `1` | `RAW_LAYER` | Raw frame bytes (e.g., ARI traces: `-l 1`) |
| `2` | `LINK_LAYER` | Link-layer payload (e.g., AWDL / WLAN beacons: `-l 2`) |
| `3` | `NETWORK_LAYER` | Network-layer payload |
| `4` | `TRANSPORT_LAYER` | Transport-layer payload |

If your protocol uses little-endian multi-byte integers (e.g., SMB, AWDL, WLAN beacons), also pass `-e` / `--littleendian`.

---

## Running on Unknown Protocols (Without Ground Truth)

When analyzing unknown, proprietary, or custom protocols where Wireshark / `tshark` has no dissector:

1. **Use the production CLIs**, which never invoke `tshark`:
   ```bash
   uv run scripts/nemesys.py data/unknown_proto.pcap
   uv run scripts/nemetyl.py data/unknown_proto.pcap
   uv run scripts/nemeftr.py data/unknown_proto.pcap
   ```
2. **Or pass `-r` / `--no-groundtruth`** to the evaluation CLIs:
   ```bash
   uv run scripts/nemesys_eval.py full -r data/unknown_proto.pcap
   uv run scripts/nemetyl_eval.py full -r data/unknown_proto.pcap
   uv run scripts/nemeftr_eval.py cluster -r data/unknown_proto.pcap
   ```
3. **Or disable ground truth programmatically** via `CachedDistances`:
   ```python
   from nemere.core.evaluationHelpers import CachedDistances

   cache = CachedDistances("data/unknown_proto.pcap", "value")
   cache.dissectGroundtruth = False
   cache.configureTokenizer("nemesys", sigma=0.9)
   cache.configureRefinement()
   cache.get()
   ```
   When `dissectGroundtruth=False`, `BaseComparator` is used instead of `MessageComparator`, bypassing `tshark` execution and storing cache files with the `-nogt-` infix.

---

## Using `nemere` as a Library & Interactive Exploration

NEMESYS, FMS, NEMETYL, NEMEFTR, and NEMEPCA are designed both as a reusable Python library (`src/nemere/`) for integration into your own scripts and for interactive exploration:

- Pass `-i` / `--interactive` to any production or evaluation CLI (`nemesys.py`, `nemetyl.py`, `nemeftr.py`, etc.) to drop into an IPython session with all inferred symbols, segments, clusters, and distance matrices pre-loaded.
- See [`scripts/nemesys.py`](../scripts/nemesys.py), [`scripts/nemetyl.py`](../scripts/nemetyl.py), and [`scripts/nemeftr.py`](../scripts/nemeftr.py) for clean examples of calling the high-level pipeline APIs (`nemere.inference.pipeline`, `nemere.alignment.pipeline`, and `nemere.inference.nemeftr_pipeline`).

---

## Running Tests

```bash
uv run pytest
```
