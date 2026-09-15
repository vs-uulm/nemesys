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
- [`test-ntp-single.env`](configs/test-ntp-single.env): Fast single-trace test configuration.

## Provenance & Logs

- **Reproducibility**: When `eval-nemesys-refined.sh` executes, it copies the active `.env` file into the generated report folder as `experiment.env`.
- **Differentiated Logs**: Each parameter combination logs to a dedicated file named `${trace}_${method}_s${sigma}.log` inside the report folder, starting with an execution metadata header.
