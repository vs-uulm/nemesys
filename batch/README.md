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
```

## Available Configurations (`batch/configs/`)

- [`default.env`](configs/default.env): Baseline evaluation run.
- [`woot2018-maxdiff100.env`](configs/woot2018-maxdiff100.env): WOOT 2018 evaluation on maxdiff-100 traces with standard refinement methods.
- [`woot2018-maxdiff1000.env`](configs/woot2018-maxdiff1000.env): WOOT 2018 evaluation on maxdiff-1000 traces.
- [`woot2018-maxdiff-all.env`](configs/woot2018-maxdiff-all.env): WOOT 2018 evaluation on all maxdiff traces (`*-100` and `*-1000`).
- [`woot2018-full-sigmas.env`](configs/woot2018-full-sigmas.env): Full sigma parameter sweep ($\sigma \in [0.1, 2.3]$).
- [`woot2018-full-refines.env`](configs/woot2018-full-refines.env): Comprehensive comparison of all refinement methods.
- [`set2025-maxdiff100.env`](configs/set2025-maxdiff100.env): 2025 dataset evaluation.
- [`test-ntp-single.env`](configs/test-ntp-single.env): Fast single-trace test configuration.

## Provenance

When `eval-nemesys-refined.sh` executes, it copies the active `.env` file into the generated report folder as `experiment.env`, guaranteeing complete provenance and reproducibility of the results.
