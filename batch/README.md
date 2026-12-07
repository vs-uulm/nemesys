# Batches

Definition of the batch evaluation run configurations used to recreate the results from the papers.

## Usage

Run the batch evaluation from the project root directory:

```bash
# Run with default configuration (batch/configs/default.env)
batch/eval-nemesys.sh

# Or specify a specific experiment configuration:
batch/eval-nemesys.sh batch/configs/woot2018-maxdiff100.env
batch/eval-nemesys.sh batch/configs/woot2018-full-sigmas.env
batch/eval-nemesys.sh batch/configs/woot2018-direct-original.env
batch/eval-nemesys.sh batch/configs/zeropca-maxdiff100.env
batch/eval-nemesys.sh batch/configs/set2025-maxdiff100.env

# Run NEMETYL message-type clustering evaluation:
batch/eval-nemetyl.sh batch/configs/nemetyl-infocom2020-100.env
batch/eval-nemetyl.sh -n batch/configs/nemetyl-test-ntp-single.env

# Run NEMEFTR field-type clustering evaluation:
batch/eval-nemeftr.sh batch/configs/nemeftr-dsn2022-100.env
batch/eval-nemeftr.sh batch/configs/nemeftr-truefields-100.env
batch/eval-nemeftr.sh -n batch/configs/nemeftr-test-ntp-single.env

# Preview execution matrix without executing (dry-run):
batch/eval-nemesys.sh -n batch/configs/woot2018-maxdiff100.env

# Set concurrency limit explicitly:
batch/eval-nemesys.sh -j 8 batch/configs/woot2018-maxdiff100.env
```

## CLI Options

- `-n`, `--dry-run`: Preview planned execution matrix, detected protocol layers, endianness, and target log paths without running jobs.
- `-j <N>`, `--jobs <N>`: Set maximum concurrent background jobs (defaults to `nproc` or 4).
- `-c <FILE>`, `--config <FILE>`: Path to `.env` configuration file.
- `-h`, `--help`: Display usage information and list available `.env` profiles.

## Available Configurations (`batch/configs/`)

- [`default.env`](configs/default.env): Baseline evaluation run.
- [`woot2018-maxdiff100.env`](configs/woot2018-maxdiff100.env): WOOT 2018 evaluation on maxdiff-100 traces with standard refinement methods.
- [`woot2018-maxdiff1000.env`](configs/woot2018-maxdiff1000.env): WOOT 2018 evaluation on maxdiff-1000 traces.
- [`woot2018-maxdiff-all.env`](configs/woot2018-maxdiff-all.env): WOOT 2018 evaluation on all maxdiff traces (`*-100` and `*-1000`).
- [`woot2018-full-sigmas.env`](configs/woot2018-full-sigmas.env): Full sigma parameter sweep ($\sigma \in [0.1, 2.3]$).
- [`woot2018-full-refines.env`](configs/woot2018-full-refines.env): Comprehensive comparison of all refinement methods.
- [`woot2018-direct-original.env`](configs/woot2018-direct-original.env): Direct WOOT 2018 BCDG evaluation (`MODE="direct"`, without `DistanceCalculator` caching) with signal plots.
- [`zeropca-maxdiff100.env`](configs/zeropca-maxdiff100.env): NEMEZERO (`TOKENIZER="zeros"`) full refinement evaluation on maxdiff-100 traces.
- [`set2025-maxdiff100.env`](configs/set2025-maxdiff100.env): 2025 dataset evaluation on `-100` traces (`.pcap` and `.pcapng`).
- [`set2025-maxdiff1000.env`](configs/set2025-maxdiff1000.env): 2025 dataset evaluation on `-1000` traces.
- [`diss2024-Table38.env`](configs/diss2024-Table38.env): Dissertation (S. Kleber 2024) Table 38 evaluation on WOOT 2018 dataset.
- [`diss2024-Table38-only100s.env`](configs/diss2024-Table38-only100s.env): Dissertation (S. Kleber 2024) Table 38 evaluation on `-100` traces only.
- [`test-ntp-single.env`](configs/test-ntp-single.env): Fast single-trace test configuration.
- [`nemetyl-infocom2020-100.env`](configs/nemetyl-infocom2020-100.env): INFOCOM 2020 NEMETYL message-type clustering evaluation across `nemesys`, `zeros`, and `tshark` on maxdiff-100 traces.
- [`nemetyl-test-ntp-single.env`](configs/nemetyl-test-ntp-single.env): Fast single-trace NEMETYL test configuration.
- [`nemeftr-dsn2022-100.env`](configs/nemeftr-dsn2022-100.env): DSN 2022 NEMEFTR field-type clustering evaluation across `nemesys` and `zeros` on maxdiff-100 traces.
- [`nemeftr-truefields-100.env`](configs/nemeftr-truefields-100.env): DSN 2022 NEMEFTR optimal-segmentation (true fields) baseline evaluation on maxdiff-100 traces.
- [`nemeftr-test-ntp-single.env`](configs/nemeftr-test-ntp-single.env): Fast single-trace NEMEFTR test configuration.

## `.env` Configuration Variables (`batch/eval-nemesys.sh`)

All NEMESYS, NEMEPCA, NEMEZERO, and direct WOOT 2018 FMS batch sweeps share the single [`eval-nemesys.sh`](eval-nemesys.sh) runner:

- `input=( ... )`: Required array of PCAP/PCAPNG paths.
- `sigmas=( ... )`: Required array of smoothing sigmas for `MODE="full"` with `TOKENIZER="nemesys"` and `MODE="direct"` with `ANALYZER="bcdg"`; optional/ignored for `TOKENIZER="zeros"` (and other non-`nemesys` tokenizers) or `MODE="direct"` with `ANALYZER="value-variance"`.
- `refines=( ... )`: Required for `MODE="full"`; optional for `MODE="direct"` (defaults to `original` for `bcdg` or `char` for `value-variance`).
- `MODE`: `"full"` (default, cached pipeline) or `"direct"` (single-pass segmentation + min/mean/max signal plots).
- `TOKENIZER`: `"nemesys"` (default) or `"zeros"` (NEMEZERO) when `MODE="full"`.
- `ANALYZER`: `"bcdg"` (default) or `"value-variance"` when `MODE="direct"`.
- `USE_LITTLE_ENDIAN`: `"auto"` (default: per-trace heuristic for `nemesys`/`bcdg`, disabled for `zeros`), `"1"`/`"true"`, or `"0"`/`"false"`.
- `REPORT_PREFIX`, `REPORT_KIND`, `REPORT_SEQ_BASE`: Optional overrides for the output folder name `reports/<prefix>-<seq>-<kind>-<commit>`.
- `EXTRA_ARGS=( ... )`: Optional array of extra flags forwarded directly to `scripts/nemesys_eval.py`.

## `.env` Configuration Variables (`batch/eval-nemetyl.sh`)

NEMETYL message-type clustering (`full`) and hierarchical cluster-merging (`meta-merge`) batch sweeps use [`eval-nemetyl.sh`](eval-nemetyl.sh):

- `input=( ... )`: Required array of PCAP/PCAPNG paths.
- `MODE`: `"full"` (default: clustering + splitting + merging) or `"meta-merge"` (hierarchical cluster-of-clusters merging).
- `segmenters=( ... )`: Optional array of segmenters (`nemesys`, `zeros`, `tshark`, `4bytesfixed`; default `( nemesys )`). Non-applicable `sigma`/`refinement` axes are automatically deduplicated per segmenter.
- `sigmas=( ... )`: Required if `nemesys` is in `segmenters`; optional otherwise.
- `refines=( ... )`: Required if `nemesys` or `zeros` is in `segmenters`; optional otherwise.
- `USE_LITTLE_ENDIAN`: `"auto"` (default: per-trace heuristic for `nemesys`, disabled for `zeros`/`tshark`/`4bytesfixed`), `"1"`/`"true"`, or `"0"`/`"false"`.
- `REPORT_PREFIX`, `REPORT_KIND`, `REPORT_SEQ_BASE`: Optional overrides (defaults: `nemetyl` / `clustering` or `meta-merge` / `413`).
- `EXTRA_ARGS=( ... )`: Optional array of extra flags forwarded directly to `scripts/nemetyl_eval.py`.

## `.env` Configuration Variables (`batch/eval-nemeftr.sh`)

All NEMEFTR field-type clustering, epsilon sweeps, true-field baselines, and separation visualizations share the single [`eval-nemeftr.sh`](eval-nemeftr.sh) runner:

- `input=( ... )`: Required array of PCAP/PCAPNG paths.
- `MODE`: `"cluster"` (default: NEMEFTR-full mode 1), `"cluster-eps"` (epsilon grid search), `"true-fields"` (optimal-segmentation baseline), `"true-fields-eps"`, or `"visualize"` (topology & 1NN histograms).
- `segmenters=( ... )`: Optional for `cluster`/`cluster-eps` (`nemesys`, `zeros`, `4bytesfixed`; default `( nemesys zeros )`). Non-applicable `sigma`/`refinement` axes are automatically deduplicated per segmenter.
- `sigmas=( ... )`: Optional for `cluster`/`cluster-eps` (default `( 1.2 )`).
- `refines=( ... )`: Optional for `cluster`/`cluster-eps` (default `( nemetyl PCAmocoSF emzcPCAmocoSF )`).
- `USE_LITTLE_ENDIAN`: `"auto"` (default: per-trace heuristic for `nemesys`, disabled for `zeros`/`4bytesfixed`), `"1"`/`"true"`, or `"0"`/`"false"`.
- `REPORT_PREFIX`, `REPORT_KIND`, `REPORT_SEQ_BASE`: Optional overrides (defaults: `cft`/`tft`/`ftrvisualize` and mode-specific kind/sequence base).
- `EXTRA_ARGS=( ... )`: Optional array of extra flags forwarded directly to `scripts/nemeftr_eval.py` (e.g., `--eps-min 0.10 --eps-max 0.40 --eps-step 0.05` or `-p`).

## Provenance & Logs

- **Direct Report Isolation**: `eval-nemesys.sh`, `eval-nemetyl.sh`, and `eval-nemeftr.sh` pass `-o "${report}/${trace}"` directly to their evaluation CLIs, so concurrent batches never collide in `reports/`.
- **Reproducibility**: Batch runners copy the active `.env` file into the generated report folder as `experiment.env`, and `finish_report` (in `batch/common.sh`) combines results, writes batch provenance to `run-metadata.md`, and refreshes `reports/index.html`.
- **Differentiated Logs**: Each parameter combination logs to a dedicated file named `${trace}_${method}_s${sigma}.log` (NEMESYS), `${trace}_${seg}_${method}_s${sigma}.log` (NEMETYL / NEMEFTR segment modes), or `${trace}_${MODE}.log` (NEMEFTR true-fields / visualize) inside the report folder, starting with an execution metadata header.

## Combining Reports (`batch/combine-reports.py`)

Evaluation outputs across traces and parameter sweeps can be aggregated with [`combine-reports.py`](combine-reports.py) (backed by `nemere.core.reportCombiner`):

```bash
# Combine both PCA condition stats and ScoreStatistics.csv (NEMESYS runs)
uv run batch/combine-reports.py nemesys reports/<report-dir>

# Run individual combiners
uv run batch/combine-reports.py nemesys-fms reports/<report-dir>
uv run batch/combine-reports.py pca-stats reports/<report-dir>

# Combine NEMETYL overall cluster statistics (.xls) and auxiliary CSVs (cluster/exotic/performance stats)
uv run batch/combine-reports.py nemetyl reports/<nemetyl-report-dir>
uv run batch/combine-reports.py nemetyl-stats reports/<nemetyl-report-dir>

# Combine NEMEFTR segment-cluster CSVs and generate scoreTable.csv
uv run batch/combine-reports.py nemeftr reports/<nemeftr-report-dir>

# Overwrite an existing combined .xls file
uv run batch/combine-reports.py nemesys-fms --force reports/<report-dir>
```

## Interactive HTML Report Overview (`batch/report-overview.py`)

Generate a self-contained HTML/JavaScript dashboard covering all batches, traces, runs, execution logs, metadata (`experiment.env`, `run-metadata.md`), and principal FMS / PCA / overlay results with clickable links to the raw data folders and files:

```bash
# Generate reports/index.html (invoked automatically by finish_report in batch/common.sh)
uv run batch/report-overview.py

# Generate and serve locally in the browser (recommended if browser restricts file:// directory views)
uv run batch/report-overview.py --serve 8080 --open

# Custom reports directory, output HTML path, and optional JSON export
uv run batch/report-overview.py --reports-dir reports --output reports/index.html --json-out reports/overview.json
```
