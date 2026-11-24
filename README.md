# NEMESYS Refactor

A modular refactoring and extension of NEMESYS, NEMETYL, and NEMEFTR for automated network protocol message format and reverse engineering analysis.

---

## Overview

NEMESYS analyzes network traces (PCAP files) to infer message formats, segment fields, and align messages using statistical byte analyses and clustering techniques.

---

## Running Analysis & Preparation Scripts

All Python commands should be run using `uv`:

```bash
# In WSL / Linux environment:
uv run scripts/nemesys.py [options] <trace.pcap>
```

### 1. Unknown-Protocol Inference (`scripts/nemesys.py`)

Production entry point for inferring message formats on **unknown protocols without ground truth** (`tshark` dissectors are never invoked).

```bash
# NEMEPCA (default: emzcPCAmocoSF refinement, sigma=1.2)
uv run scripts/nemesys.py <trace.pcap>

# Classic WOOT 2018 NEMESYS (original refinement, sigma=0.6)
uv run scripts/nemesys.py -f original -s 0.6 <trace.pcap>
```

**Key Options:**
- `-f`, `--refinement {none,original,base,nemetyl,zero,zeroPCA,PCA1,PCA,PCAmoco,PCAmocoSF,zerocharPCAmoco,zerocharPCAmocoSF,emzcPCAmocoSF}`: Segment refinement method (default: `emzcPCAmocoSF`).
- `-s`, `--sigma <float>`: Gaussian smoothing sigma (default: `1.2` for PCA refinements, `0.6` for non-PCA refinements).
- `-l`, `--layer <int>`: Protocol layer to extract (default: top layer `-1`).
- `-e`, `--littleendian`: Presume little-endian byte order.
- `--no-tikz`: Skip writing `inferredMessages.tikz`.
- `-o`, `--output-dir <dir>`: Custom output directory for TikZ, cluster CSVs, and run metadata.
- `-i`, `--interactive`: Open an IPython session with inferred `symbols`, `refinedSymbols`, `segmentsPerMsg`, and `refinedPerMsg`.

Additional standalone production entry points are also available in `scripts/`:
- `scripts/nemetyl.py`: Message-type inference via sequence alignment on unknown protocols (NEMETYL, INFOCOM 2020; never invokes `tshark`).
- `scripts/nemeftr.py`: Field-type recognition via segment clustering on unknown protocols (NEMEFTR, DSN 2022; never invokes `tshark`).

```bash
# NEMETYL unknown-protocol message-type identification (default: nemesys, zerocharPCAmocoSF, sigma=0.9)
uv run scripts/nemetyl.py [options] <trace.pcap>

# NEMEFTR unknown-protocol field-type recognition (default: nemesys, zerocharPCAmocoSF, sigma=0.9)
uv run scripts/nemeftr.py [options] <trace.pcap>
```

### 2. Dissertation Evaluation & Paper Figures (`scripts/nemesys_eval.py`, `scripts/nemetyl_eval.py`, `scripts/nemeftr_eval.py`)

Consolidated evaluation CLIs exposing subcommands for ground-truth benchmarking against `tshark` dissectors and reproducing publication plots:

```bash
# Full NEMESYS / NEMEPCA refinement evaluation (FMS, overlays, optional PCA plots)
uv run scripts/nemesys_eval.py full [options] <trace.pcap>

# NEMEZERO (zero-slice tokenizer) refinement evaluation
uv run scripts/nemesys_eval.py full --tokenizer zeros [options] <trace.pcap>

# Direct single-pass WOOT 2018 evaluation + min/mean/max signal plot (BCDG or ValueVariance)
uv run scripts/nemesys_eval.py direct [options] <trace.pcap>
uv run scripts/nemesys_eval.py direct --analyzer value-variance [options] <trace.pcap>

# WOOT 2018 field-boundary deviation histogram
uv run scripts/nemesys_eval.py deviation-plot [options] <trace.pcap>

# Full NEMETYL message-type clustering, splitting, and merging evaluation (INFOCOM 2020)
uv run scripts/nemetyl_eval.py full [options] <trace.pcap>

# Hierarchical cluster-of-clusters (meta-merge) NEMETYL experiment
uv run scripts/nemetyl_eval.py meta-merge [options] <trace.pcap>

# NEMEFTR field-type clustering evaluation (DSN 2022)
uv run scripts/nemeftr_eval.py cluster [options] <trace.pcap>
uv run scripts/nemeftr_eval.py cluster-eps [options] <trace.pcap>

# NEMEFTR optimal-segmentation (true fields) baseline & separation plots
uv run scripts/nemeftr_eval.py true-fields [options] <trace.pcap>
uv run scripts/nemeftr_eval.py true-fields-eps [options] <trace.pcap>
uv run scripts/nemeftr_eval.py visualize [options] <trace.pcap>
```

**Replaced Scripts & Unified CLI Commands:**

| Former Script | Unified CLI Command |
| --- | --- |
| `scripts/nemepca.py` | `uv run scripts/nemesys.py <trace.pcap>` |
| `scripts/research_nemesys_pca-refinement.py` | `uv run scripts/nemesys_eval.py full <trace.pcap>` |
| `scripts/research_nemezero_pca-refinement.py` | `uv run scripts/nemesys_eval.py full --tokenizer zeros <trace.pcap>` |
| `scripts/research_nemesys_fms.py` | `uv run scripts/nemesys_eval.py direct <trace.pcap>` |
| `scripts/research_nemesys_vd.py` | `uv run scripts/nemesys_eval.py direct --analyzer value-variance <trace.pcap>` |
| `scripts/research_nemesys_field-deviation-plot.py` | `uv run scripts/nemesys_eval.py deviation-plot <trace.pcap>` |
| `scripts/transform_combine-nemesys-fms.py` | `uv run batch/combine-reports.py nemesys-fms <report-dir>` |
| `scripts/transform_combine-stats.py` | `uv run batch/combine-reports.py pca-stats <report-dir>` |
| `scripts/transform_combine-nemetyl-results.py` | `uv run batch/combine-reports.py nemetyl <report-dir>` |
| `scripts/research_nemetyl_align-segments.py` | `uv run scripts/nemetyl_eval.py full <trace.pcap>` |
| `scripts/exploratory_nemetyl_cluster_merging.py` | `uv run scripts/nemetyl_eval.py meta-merge <trace.pcap>` |
| `batch/eval-nemetyl-messagetype.sh` | `batch/eval-nemetyl.sh [config.env]` |
| `scripts/nemeftr-prod_cluster-segments.py` | `uv run scripts/nemeftr.py <trace.pcap>` |
| `scripts/research_nemeftr_cluster-segments.py` | `uv run scripts/nemeftr_eval.py cluster <trace.pcap>` |
| `scripts/research_nemeftr_cluster-segments_iterate-eps.py` | `uv run scripts/nemeftr_eval.py cluster-eps <trace.pcap>` |
| `scripts/research_nemeftr_cluster-true-fields.py` | `uv run scripts/nemeftr_eval.py true-fields <trace.pcap>` |
| `scripts/research_nemeftr_cluster-true-fields_iterate-eps.py` | `uv run scripts/nemeftr_eval.py true-fields-eps <trace.pcap>` |
| `scripts/research_visualize_fieldtype_separation.py` | `uv run scripts/nemeftr_eval.py visualize <trace.pcap>` |
| `scripts/transform_cluster-statistics.py` | `uv run batch/combine-reports.py nemeftr <report-dir>` |
| `batch/eval-nemeftr-*.sh` (5 scripts) | `batch/eval-nemeftr.sh [config.env]` |

Remaining `scripts/exploratory_*.py` scripts remain available for targeted exploratory experiments.

### 3. Trace Preparation & Filtering (`scripts/prep_filter-maxdiff-trace.py`)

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

1. Use the production CLIs (`scripts/nemesys.py`, `scripts/nemetyl.py`, or `scripts/nemeftr.py`), which never invoke `tshark`:
   ```bash
   uv run scripts/nemesys.py data/unknown_proto.pcap
   uv run scripts/nemetyl.py data/unknown_proto.pcap
   uv run scripts/nemeftr.py data/unknown_proto.pcap
   ```
   Or pass `-r` / `--no-groundtruth` to `scripts/nemesys_eval.py full`, `scripts/nemetyl_eval.py full`, or `scripts/nemeftr_eval.py cluster`:
   ```bash
   uv run scripts/nemesys_eval.py full -r data/unknown_proto.pcap
   uv run scripts/nemetyl_eval.py full -r data/unknown_proto.pcap
   uv run scripts/nemeftr_eval.py cluster -r data/unknown_proto.pcap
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
