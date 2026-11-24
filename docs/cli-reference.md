# CLI Reference & Legacy Script Migration

All Python entry points in `scripts/` support `-h` / `--help` and should be executed from the repository root via `uv run`.

---

## 1. Production CLIs (Unknown Protocols, No Ground Truth)

These entry points **never invoke `tshark`** and isolate all outputs (TikZ diagrams, cluster CSVs, optional plots, and `run-metadata.md`) under `-o <dir>` (defaulting to `reports/<trace>/`).

### Field-Boundary Segmentation (`scripts/nemesys.py`)

```bash
# NEMEPCA (default: emzcPCAmocoSF refinement, sigma=1.2)
uv run scripts/nemesys.py <trace.pcap>

# Classic WOOT 2018 NEMESYS (original refinement, sigma=0.6)
uv run scripts/nemesys.py -f original -s 0.6 <trace.pcap>
```

**Key options:**
- `-f`, `--refinement {none,original,base,nemetyl,zero,zeroPCA,PCA1,PCA,PCAmoco,PCAmocoSF,zerocharPCAmoco,zerocharPCAmocoSF,emzcPCAmocoSF}`: Segment refinement method (default: `emzcPCAmocoSF`).
- `-s`, `--sigma <float>`: Gaussian smoothing sigma (default: `1.2` for PCA refinements, `0.6` for non-PCA refinements).
- `-l`, `--layer <int>`: Protocol layer to extract (default: top layer `-1`).
- `-e`, `--littleendian`: Presume little-endian byte order.
- `--no-tikz`: Skip writing `inferredMessages.tikz`.
- `-o`, `--output-dir <dir>`: Custom output directory.
- `-i`, `--interactive`: Open an IPython session with `symbols`, `refinedSymbols`, `segmentsPerMsg`, and `refinedPerMsg`.

### Message-Type Identification (`scripts/nemetyl.py`)

Infers message types via continuous segment similarity, sequence alignment, and clustering (INFOCOM 2020):

```bash
# Default: nemesys tokenizer, zerocharPCAmocoSF refinement, sigma=0.9
uv run scripts/nemetyl.py [options] <trace.pcap>
```

### Field-Type Recognition (`scripts/nemeftr.py`)

Classifies field data types via Canberra dissimilarity and DBSCAN clustering (DSN 2022, NEMEFTR-full mode 1):

```bash
# Default: nemesys tokenizer, zerocharPCAmocoSF refinement, sigma=0.9
uv run scripts/nemeftr.py [options] <trace.pcap>
```

---

## 2. Unified Evaluation & Paper-Figure CLIs

These CLIs benchmark inference against `tshark` ground-truth dissectors (FMS, precision/recall, overlays) and reproduce publication figures. For large parameter sweeps across traces, see [`batch/README.md`](../batch/README.md).

### NEMESYS / NEMEPCA Evaluation (`scripts/nemesys_eval.py`)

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
```

### NEMETYL Evaluation (`scripts/nemetyl_eval.py`)

```bash
# Full NEMETYL message-type clustering, splitting, and merging evaluation (INFOCOM 2020)
uv run scripts/nemetyl_eval.py full [options] <trace.pcap>

# Hierarchical cluster-of-clusters (meta-merge) experiment
uv run scripts/nemetyl_eval.py meta-merge [options] <trace.pcap>
```

### NEMEFTR Evaluation (`scripts/nemeftr_eval.py`)

```bash
# NEMEFTR field-type clustering evaluation (DSN 2022)
uv run scripts/nemeftr_eval.py cluster [options] <trace.pcap>

# Epsilon parameter grid sweep over inferred segments
uv run scripts/nemeftr_eval.py cluster-eps [--eps-min 0.10 --eps-max 0.50 --eps-step 0.05] <trace.pcap>

# Optimal-segmentation (true fields) baseline & epsilon sweep
uv run scripts/nemeftr_eval.py true-fields [options] <trace.pcap>
uv run scripts/nemeftr_eval.py true-fields-eps [options] <trace.pcap>

# True field-type separation topology & 1NN histograms
uv run scripts/nemeftr_eval.py visualize [options] <trace.pcap>
```

### Exploratory PCA Feasibility Studies (`scripts/exploratory_pca_investigations.py`)

Preserves negative-result feasibility studies from NEMEPCA development (Factor Analysis sphericity/KMO tests, boundary wobbling, non-relevant common-bounds inspection, and full segment-distance manifold plotting):

```bash
uv run scripts/exploratory_pca_investigations.py [--factor-analysis] [--wobble] [--common-bounds] [--plot-segment-distances] [-o <dir>] <trace.pcap>
```

---

## 3. Trace Preparation Scripts (`prep_*`)

- **`scripts/prep_deduplicate-trace.py <trace.pcap>`**:
  Detect identical payloads and deduplicate traces (ignoring encapsulation metadata) up to a configurable packet limit.
- **`scripts/prep_filter-maxdiff-trace.py [options] <trace.pcap>`**:
  Filter a PCAP for the subset of packets with maximum difference to all other messages.
  - `-p`, `--percent <float>`: Target percentage or message count.
  - `-s`, `--sigma <float>`: Sigma for initial segmentation during filtering.
  - `-r`, `--no-groundtruth`: Bypass ground-truth checks for traces without a `tshark` dissector.

---

## 4. PCAP Inspection & Dissector Check Scripts (`check_*`, `debug_*`)

> **Note:** Dissector checks are only needed for **ground-truth validation (FMS)**, not for running NEMESYS / NEMETYL / NEMEFTR on unknown protocols.
> Before validating a new PCAP with FMS, verify that `tshark` dissects all fields cleanly and that any protocol-specific field mappings in `nemere.validation` recognize them.

- **`scripts/check_pcap-info.py <trace.pcap>`**:
  Parse a PCAP, print packet statistics and byte frequency summaries, and optionally open an IPython shell (`-i`).
- **`scripts/check_parse-json.py <trace.pcap>`**:
  Dissect a PCAP via `tshark` JSON output and parse it into `DissectedMessage` objects to check for unknown or unparseable fields.
- **`scripts/check_parse-compare.py <trace.pcap>`**:
  Compare the current JSON dissector parser against the legacy parser to verify field-parsing consistency.
- **`scripts/debug_parsing.py --file <trace.pcap>`**:
  Inspect raw dissector output when troubleshooting new protocols.

---

## 5. Legacy Script Migration Table

All former standalone research, production, transformation, and batch scripts have been consolidated into the unified CLIs below:

| Former Script | Unified Replacement |
| --- | --- |
| `scripts/nemepca.py` | `uv run scripts/nemesys.py <trace.pcap>` |
| `scripts/nemesys_pca-refinement.py` / `scripts/research_nemesys_pca-refinement.py` | `uv run scripts/nemesys_eval.py full <trace.pcap>` |
| `scripts/nemezero_pca-refinement.py` / `scripts/research_nemezero_pca-refinement.py` | `uv run scripts/nemesys_eval.py full --tokenizer zeros <trace.pcap>` |
| `scripts/nemesys_fms.py` / `scripts/research_nemesys_fms.py` | `uv run scripts/nemesys_eval.py direct <trace.pcap>` |
| `scripts/research_nemesys_vd.py` | `uv run scripts/nemesys_eval.py direct --analyzer value-variance <trace.pcap>` |
| `scripts/nemesys_field-deviation-plot.py` / `scripts/research_nemesys_field-deviation-plot.py` | `uv run scripts/nemesys_eval.py deviation-plot <trace.pcap>` |
| `scripts/nemetyl_align-segments.py` / `scripts/research_nemetyl_align-segments.py` | `uv run scripts/nemetyl_eval.py full <trace.pcap>` |
| `scripts/exploratory_nemetyl_cluster_merging.py` | `uv run scripts/nemetyl_eval.py meta-merge <trace.pcap>` |
| `scripts/nemeftr-prod_cluster-segments.py` | `uv run scripts/nemeftr.py <trace.pcap>` |
| `scripts/nemeftr_cluster-segments.py` / `scripts/research_nemeftr_cluster-segments.py` | `uv run scripts/nemeftr_eval.py cluster <trace.pcap>` |
| `scripts/research_nemeftr_cluster-segments_iterate-eps.py` | `uv run scripts/nemeftr_eval.py cluster-eps <trace.pcap>` |
| `scripts/nemeftr_cluster-true-fields.py` / `scripts/research_nemeftr_cluster-true-fields.py` | `uv run scripts/nemeftr_eval.py true-fields <trace.pcap>` |
| `scripts/research_nemeftr_cluster-true-fields_iterate-eps.py` | `uv run scripts/nemeftr_eval.py true-fields-eps <trace.pcap>` |
| `scripts/research_visualize_fieldtype_separation.py` | `uv run scripts/nemeftr_eval.py visualize <trace.pcap>` |
| `scripts/transform_combine-nemesys-fms.py` | `uv run batch/combine-reports.py nemesys-fms <report-dir>` |
| `scripts/transform_combine-stats.py` | `uv run batch/combine-reports.py pca-stats <report-dir>` |
| `scripts/transform_combine-nemetyl-results.py` | `uv run batch/combine-reports.py nemetyl <report-dir>` |
| `scripts/transform_cluster-statistics.py` | `uv run batch/combine-reports.py nemeftr <report-dir>` |
| `batch/eval-nemesys-refined.sh`, `batch/eval-zeropca-refine.sh` | `batch/eval-nemesys.sh [config.env]` |
| `batch/eval-nemetyl-messagetype.sh` | `batch/eval-nemetyl.sh [config.env]` |
| `batch/eval-nemeftr-*.sh` (5 scripts) | `batch/eval-nemeftr.sh [config.env]` |
| `netzob_fms.py`, `netzob_messagetypes.py` | Removed (Netzob dependency replaced by Scapy / `nemere.core.pcap_importer`) |
