# NEMESYS Refactor

A modular refactoring and extension of NEMESYS and NEMETYL for automated network protocol message format and reverse engineering analysis.

---

## Overview

NEMESYS analyzes network traces (PCAP files) to infer message formats, segment fields, and align messages using statistical byte analyses and clustering techniques.

---

## Running Analysis & Preparation Scripts

All Python commands should be run using `uv`:

```bash
# In WSL / Linux environment:
uv run scripts/research_nemesys_pca-refinement.py [options] <trace.pcap>
```

### 1. Format Inference & PCA Refinement (`scripts/research_nemesys_pca-refinement.py`)

Performs NEMESYS segmentation followed by refinement (such as PCA or consecutive chars) and clustering.

```bash
uv run scripts/research_nemesys_pca-refinement.py [options] <trace.pcap>
```

**Key Options:**
- `-s`, `--sigma <float>`: Gaussian smoothing parameter sigma for bit-variance inflection detection (default: trace lookup or `0.9`).
- `-f`, `--refinement {none,base,nemetyl,PCA,zero,zeroPCA,...}`: Message format refinement method to apply (default: `none`).
- `-l`, `--layer <int>`: Protocol layer to extract (default: top layer `-1`).
- `-r`, `--no-groundtruth`, `--no-ground-truth`: **Bypass ground truth checks**. Runs the pipeline on datasets where no Wireshark / `tshark` dissector or ground truth is available. Skips ground truth verification, FMS evaluation, and True overlay generation.
- `--plot`: Generate visualizations and plots of segmentation/clustering results.

### 2. Trace Preparation & Filtering (`scripts/prep_filter-maxdiff-trace.py`)

Prepares and filters packet traces by value commonality.

```bash
uv run scripts/prep_filter-maxdiff-trace.py [options] <trace.pcap>
```

**Key Options:**
- `-p`, `--percent <float>`: Target percentage or message count for trace filtering.
- `-s`, `--sigma <float>`: Sigma value for initial segmentation during filtering.
- `-r`, `--no-groundtruth`, `--no-ground-truth`: **Bypass ground truth checks**. Skips comparator parsing and ground truth statistics collection when no dissector is available for the dataset.

---

## Running on Datasets Without Ground Truth

When working with unknown, proprietary, or custom protocols where Wireshark / `tshark` lacks a dissector:

1. Use the `-r` (or `--no-groundtruth` / `--no-ground-truth`) flag on CLI scripts:
   ```bash
   uv run scripts/research_nemesys_pca-refinement.py -r data/unknown_proto.pcap
   ```
2. In Python code, use `CachedDistances`:
   ```python
   from nemere.core.evaluationHelpers import CachedDistances

   cache = CachedDistances(pcap_path, "value")
   cache.dissectGroundtruth = False
   cache.configureTokenizer("nemesys", sigma=0.9)
   cache.configureRefinement()
   cache.get()
   ```
   When `dissectGroundtruth=False`, `BaseComparator` is used instead of `MessageComparator`, bypassing `tshark` execution and outputting cache files with the `-nogt-` infix.

---

## Running Tests

Run the pytest suite:

```bash
uv run pytest
```
