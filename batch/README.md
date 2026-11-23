# Batches

Definition of the batch evaluation run configurations used to recreate the results from the papers.

## Usage

Run the batch evaluation from the project root directory:

```bash
# Run with default configuration (batch/configs/default.env)
batch/eval-nemesys-refined.sh

# Or specify a specific experiment configuration:
batch/eval-nemesys-refined.sh batch/configs/woot2018-maxdiff100.env
batch/eval-nemesys-refined.sh batch/configs/woot2018-full-sigmas.env
batch/eval-nemesys-refined.sh batch/configs/set2025-maxdiff100.env

# Preview execution matrix without executing (dry-run):
batch/eval-nemesys-refined.sh -n batch/configs/woot2018-maxdiff100.env

# Set concurrency limit explicitly:
batch/eval-nemesys-refined.sh -j 8 batch/configs/woot2018-maxdiff100.env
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
- [`set2025-maxdiff100.env`](configs/set2025-maxdiff100.env): 2025 dataset evaluation on `-100` traces (`.pcap` and `.pcapng`).
- [`set2025-maxdiff1000.env`](configs/set2025-maxdiff1000.env): 2025 dataset evaluation on `-1000` traces.
- [`diss2024-Table38.env`](configs/diss2024-Table38.env): Dissertation (S. Kleber 2024) Table 38 evaluation on WOOT 2018 dataset.
- [`diss2024-Table38-only100s.env`](configs/diss2024-Table38-only100s.env): Dissertation (S. Kleber 2024) Table 38 evaluation on `-100` traces only.
- [`test-ntp-single.env`](configs/test-ntp-single.env): Fast single-trace test configuration.

## Provenance & Logs

- **Reproducibility**: When `eval-nemesys-refined.sh` executes, it copies the active `.env` file into the generated report folder as `experiment.env` and writes batch provenance to `run-metadata.md`.
- **Differentiated Logs**: Each parameter combination logs to a dedicated file named `${trace}_${method}_s${sigma}.log` inside the report folder, starting with an execution metadata header.

## Combining Reports (`batch/combine-reports.py`)

Evaluation outputs across traces and parameter sweeps can be aggregated with [`combine-reports.py`](combine-reports.py) (backed by `nemere.core.reportCombiner`, also exposed as individual `scripts/transform_combine-*.py` scripts):

```bash
# Combine both PCA condition stats and ScoreStatistics.csv (NEMESYS runs)
uv run batch/combine-reports.py nemesys reports/<report-dir>

# Run individual combiners
uv run batch/combine-reports.py nemesys-fms reports/<report-dir>
uv run batch/combine-reports.py pca-stats reports/<report-dir>
uv run batch/combine-reports.py nemetyl reports/<nemetyl-report-dir>

# Overwrite an existing combined .xls file
uv run batch/combine-reports.py nemesys-fms --force reports/<report-dir>
```

## Interactive HTML Report Overview (`batch/report-overview.py`)

Generate a self-contained HTML/JavaScript dashboard covering all batches, traces, runs, execution logs, metadata (`experiment.env`, `run-metadata.md`), and principal FMS / PCA / overlay results with clickable links to the raw data folders and files:

```bash
# Generate reports/index.html (invoked automatically at the end of eval-nemesys-refined.sh)
uv run batch/report-overview.py

# Generate and serve locally in the browser (recommended if browser restricts file:// directory views)
uv run batch/report-overview.py --serve 8080 --open

# Custom reports directory, output HTML path, and optional JSON export
uv run batch/report-overview.py --reports-dir reports --output reports/index.html --json-out reports/overview.json
```
