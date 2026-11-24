# NEMERE — NEMESYS, NEMETYL, NEMEFTR, and NEMEPCA

An integrated proof-of-concept implementation of concepts, methods, and algorithms for automated binary network protocol reverse engineering developed during the dissertation of **Stephan Kleber** ([ORCID 0000-0001-9836-4897](https://orcid.org/0000-0001-9836-4897)), formerly *Institute of Distributed Systems, Ulm University*.

**Code author:** Stephan Kleber ([stephan.kleber@rwu.de](mailto:stephan.kleber@rwu.de)), formerly *Institute of Distributed Systems, Ulm University*

---

## Implemented Methods

- **NEMESYS & FMS (WOOT 2018)** — *NEtwork MEssage Syntax analysYS* derives field boundaries from the intrinsic distribution of byte-value changes within individual binary messages; includes the **Format Match Score (FMS)**, the first quantitative quality metric for message format inference.
- **NEMETYL (INFOCOM 2020)** — *NEtwork MEssage TYpe identification by aLignment* identifies protocol message types by computing continuous Canberra dissimilarity between segments, aligning similar segments across messages, and clustering messages by structural similarity.
- **NEMEFTR (DSN / DCDS 2022)** — *Network Message Field Type Classification and Recognition* clusters inferred segments of unknown binary protocols by data type using Canberra dissimilarity and DBSCAN clustering as a form of semantic deduction.
- **NEMEPCA (CNS 2022)** — *PCA for Network Message Segmentation* refines initial coarse field segmentations using Principal Component Analysis (PCA) to discover linearly correlated variance across sets of message segments and relocate boundaries closer to true protocol fields.

All methods are designed both as a reusable Python library (`src/nemere/`) for integration into custom scripts or interactive IPython sessions and via ready-to-use CLI entry points in `scripts/`.

---

## Quick Start

**Requirements:** Python >= 3.10, [`uv`](https://docs.astral.sh/uv/), and `libpcap-dev` (`sudo apt-get install libpcap-dev`).
`tshark` (Wireshark) is **optional** and only needed when running ground-truth validation (FMS / `nemere.validation`).

```bash
# 1. Install dependencies (Linux / WSL)
uv sync

# 2. Analyze an unknown binary protocol trace (no tshark required):
uv run scripts/nemesys.py data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap   # Field segmentation (NEMEPCA)
uv run scripts/nemetyl.py data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap   # Message types (NEMETYL)
uv run scripts/nemeftr.py data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap   # Field data types (NEMEFTR)

# 3. Run ground-truth evaluation against tshark dissectors:
uv run scripts/nemesys_eval.py full <trace.pcap>
uv run scripts/nemetyl_eval.py full <trace.pcap>
uv run scripts/nemeftr_eval.py cluster <trace.pcap>
```

---

## Documentation

| Document | Contents |
| --- | --- |
| [**Getting Started & Installation**](docs/getting-started.md) | System requirements, `tshark` setup, protocol layer selection (`-l`), unknown-protocol workflows, and Python library usage |
| [**CLI Reference & Legacy Migration**](docs/cli-reference.md) | Production CLIs, unified evaluation CLIs, trace preparation (`prep_*`), dissector checks (`check_*`), exploratory PCA studies, and legacy-script migration table |
| [**Scientific Publications & Citations**](docs/citations.md) | Full author/venue details, method descriptions, paper links, and ready-to-paste BibTeX entries |
| [**Batch Evaluation & Report Overview**](batch/README.md) | Paper-reproduction batch sweeps (`eval-nemesys.sh`, `eval-nemetyl.sh`, `eval-nemeftr.sh`), `.env` profiles, `combine-reports.py`, and the interactive HTML dashboard (`report-overview.py`) |
| [**Evaluation Trace Sources**](data/Sources.md) | Provenance and references for included PCAP evaluation traces |
| [**Protocol Dissector Notes**](src/nemere/validation/protocols/README.md) | Protocol-specific notes for ground-truth dissector validation |

---

## Citation Recommendations

If you use this software or any of its methods in scientific work, please cite the corresponding publication(s) — see [**docs/citations.md**](docs/citations.md) for complete BibTeX entries:

- **NEMESYS & FMS (WOOT 2018):**
  *S. Kleber, H. Kopp, and F. Kargl*: "NEMESYS: Network Message Syntax Reverse Engineering by Analysis of the Intrinsic Structure of Individual Messages", in *12th USENIX Workshop on Offensive Technologies*, Baltimore, MD, USA, 2018. ([Paper](https://www.usenix.org/conference/woot18/presentation/kleber) · [BibTeX](https://www.usenix.org/biblio/export/bibtex/220576))
- **NEMETYL (INFOCOM 2020):**
  *S. Kleber, R. W. van der Heijden, and F. Kargl*: "Message Type Identification of Binary Network Protocols using Continuous Segment Similarity", in *IEEE International Conference on Computer Communications*, 2020. ([arXiv](https://arxiv.org/abs/2002.03391))
- **NEMEFTR (DSN / DCDS 2022):**
  *S. Kleber, M. Stute, M. Hollick, and F. Kargl*: "Network Message Field Type Classification and Recognition for Unknown Binary Protocols", in *Proceedings of the DSN Workshop on Data-Centric Dependability and Security (DCDS)*, Baltimore, MD, USA: IEEE/IFIP, 2022.
- **NEMEPCA (CNS 2022):**
  *S. Kleber and F. Kargl*: "Refining Network Message Segmentation with Principal Component Analysis", in *Proceedings of the Tenth Annual IEEE Conference on Communications and Network Security (CNS)*, Austin, TX, USA: IEEE, 2022.

---

## Running Tests

```bash
uv run pytest
```

---

## Disclaimer & Feedback

This is highly experimental research software and by no means guaranteed to be fit for productive use. In particular, it has not been tested across all platforms, Python environments, and dependency combinations. If you run into any problems during deployment or usage, please feel encouraged to provide feedback or ask questions via email ([stephan.kleber@rwu.de](mailto:stephan.kleber@rwu.de)), via a GitHub issue, or via a pull request.
