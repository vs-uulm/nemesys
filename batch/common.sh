#!/usr/bin/env bash
#
# Shared helper functions for batch evaluation scripts.
#

set -u

# Ensure script is run from the project root folde
check_project_root() {
  if [ ! -d "src" ] || [ ! -d "reports" ]; then
    echo "Run this script from the project's root folder. Create a 'reports' folder there to hold the results." >&2
    exit 1
  fi
}

# Display standard usage and available configurations
show_common_help() {
  local script_name="${1:-$0}"
  cat <<EOF
Usage: $script_name [OPTIONS] [path/to/config.env]

Options:
  -n, --dry-run          Print planned execution matrix and commands without running
  -j, --jobs <NUM>       Maximum number of concurrent jobs (default: min(nproc, RAM/4GiB))
  -c, --config <FILE>    Batch configuration file (.env)
  -h, --help             Show this help message

Available configurations (in batch/configs/):
EOF
  for f in batch/configs/*.env; do
    if [ -f "$f" ]; then
      local desc
      desc=$(grep -E '^DESCRIPTION=' "$f" 2>/dev/null | head -n1 | cut -d= -f2- | tr -d '"' || true)
      printf "  %-35s %s\n" "$f" "$desc"
    fi
  done
}

# Parse standard CLI flags and load the environment configuration file
parse_common_flags() {
  check_project_root

  ORIG_ARGS=("$@")
  DRY_RUN=0
  CONFIG_FILE=""
  CLI_JOBS=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      -n|--dry-run)
        DRY_RUN=1
        shift
        ;;
      -j|--jobs)
        if [[ -z "${2:-}" || "$2" =~ ^- ]]; then
          echo "Error: -j/--jobs requires an integer argument." >&2
          exit 1
        fi
        CLI_JOBS="$2"
        shift 2
        ;;
      -j*)
        CLI_JOBS="${1#-j}"
        shift
        ;;
      -c|--config)
        if [[ -z "${2:-}" ]]; then
          echo "Error: -c/--config requires a file path." >&2
          exit 1
        fi
        CONFIG_FILE="$2"
        shift 2
        ;;
      -h|--help)
        if declare -f show_help >/dev/null 2>&1; then
          show_help
        else
          show_common_help "$0"
        fi
        exit 0
        ;;
      -*)
        echo "Error: Unknown option '$1'." >&2
        echo "Run '$0 --help' for usage." >&2
        exit 1
        ;;
      *)
        if [[ -z "${CONFIG_FILE}" ]]; then
          CONFIG_FILE="$1"
        else
          echo "Error: Unexpected positional argument '$1'." >&2
          exit 1
        fi
        shift
        ;;
    esac
  done

  # Load batch configuration
  CONFIG_FILE="${CONFIG_FILE:-batch/configs/default.env}"
  if [ ! -f "${CONFIG_FILE}" ]; then
    echo "Error: Configuration file '${CONFIG_FILE}' not found." >&2
    echo "Usage: $0 [OPTIONS] [path/to/config.env]" >&2
    exit 1
  fi

  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"

  if [ -z "${input+x}" ] || [ "${#input[@]}" -eq 0 ]; then
    echo "Error: '${CONFIG_FILE}' must define a non-empty array for 'input'." >&2
    exit 1
  fi

  if [ -n "${CLI_JOBS}" ]; then
    MAX_JOBS="${CLI_JOBS}"
  elif [ -z "${MAX_JOBS:-}" ]; then
    local cpu_jobs mem_kb mem_jobs mem_per_job_gb
    cpu_jobs=$(nproc 2>/dev/null || echo 4)
    mem_per_job_gb="${MEM_PER_JOB_GB:-4}"
    mem_kb=$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || true)
    if [[ "${mem_kb}" =~ ^[0-9]+$ ]] && [ "${mem_per_job_gb}" -gt 0 ]; then
      mem_jobs=$(( mem_kb / 1024 / 1024 / mem_per_job_gb ))
      [ "${mem_jobs}" -lt 1 ] && mem_jobs=1
      MAX_JOBS=$(( cpu_jobs < mem_jobs ? cpu_jobs : mem_jobs ))
    else
      MAX_JOBS="${cpu_jobs}"
    fi
  fi

  export MPLBACKEND="${MPLBACKEND:-Agg}"
}

# Determine protocol layer option for a given trace
get_trace_layer() {
  local fn="$1"
  case "${fn}" in
    */ari_*)
      printf '%s\n' "-l 1"
      ;;
    */awdl-*|*/au-*|*/wlan-beacons-*)
      printf '%s\n' "-l 2"
      ;;
    *)
      printf ''
      ;;
  esac
}

# Determine little-endian option for a given trace
get_trace_endian() {
  local fn="$1"
  case "${fn}" in
    */ari_*|*/awdl-*|*/au-*|*/smb*|*/wlan-beacons-*)
      printf '%s\n' "-e"
      ;;
    *)
      printf ''
      ;;
  esac
}

# Initialize report output directory sequence number and provenance metadata
init_output_dir() {
  local prefix="$1"
  local pattern="$2"
  local default_base="$3"
  local suffix="${4:-}"

  local latest_num
  latest_num=$(find reports -maxdepth 1 -type d -name "${pattern}" 2>/dev/null \
    | sed -E "s/^.*[/-]${prefix//-/_}[-_]([0-9]+)-.*$/\1/; s/^.*[-_]([0-9]+)-.*$/\1/" \
    | sort -n \
    | tail -1)

  local next_num=$(( ${latest_num:-$default_base} + 1 ))
  local cftnpad
  cftnpad=$(printf "%03d" "${next_num}")
  local currcomm
  currcomm=$(git log -1 --format="%h" 2>/dev/null || echo "unknown")

  if [ -n "${suffix}" ]; then
    report="reports/${prefix}-${cftnpad}-${suffix}-${currcomm}"
  else
    report="reports/${prefix}-${cftnpad}-${currcomm}"
  fi

  if [ "${DRY_RUN:-0}" -eq 0 ]; then
    mkdir -p "${report}"
    if [ -n "${CONFIG_FILE:-}" ] && [ -f "${CONFIG_FILE}" ]; then
      cp "${CONFIG_FILE}" "${report}/experiment.env"
    fi
  fi
}

# Print standardized experiment overview banne
print_banner() {
  echo "=================================================="
  if [ "${DRY_RUN:-0}" -eq 1 ]; then
    echo "MODE               : DRY RUN (no commands will be executed)"
  fi
  echo "Report Destination : ${report}"
  echo "Configuration File : ${CONFIG_FILE}"
  [ -n "${DESCRIPTION:-}" ] && echo "Description        : ${DESCRIPTION}"
  echo "Inputs (${#input[@]})     : ${input[*]}"
  for kv in "$@"; do
    [ -n "$kv" ] && echo "$kv"
  done
  echo "Total Runs         : ${total_runs}"
  echo "Max Concurrent Jobs: ${MAX_JOBS}"
  echo "=================================================="
}

# Job pool state
declare -a pids=()
declare -A pid_info=()
declare -a failed_jobs=()
failed_count=0

# Cleanup handler for background jobs
cleanup_background_jobs() {
  local exit_code=$?
  trap - INT TERM EXIT
  if [ ${#pids[@]} -gt 0 ]; then
    echo "Terminating ${#pids[@]} running background job(s)..." >&2
    for pid in "${pids[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
  fi
  if [ $exit_code -ne 0 ]; then
    exit $exit_code
  fi
}

# Register traps for graceful termination
setup_traps() {
  trap cleanup_background_jobs INT TERM EXIT
}

# Execute a single evaluation step with background concurrency throttling
execute_step() {
  local log_file="$1"
  local info_label="$2"
  local header_text="$3"
  shift 3
  local cmd=("$@")

  # Prepend execution header to individual log file
  {
    printf '%s\n' "${header_text}"
    echo "Started:     $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    echo "Command:     ${cmd[*]}"
    echo "=================================================="
  } > "${log_file}"

  echo "Starting ${cmd[*]} -> $(basename "${log_file}")..."
  "${cmd[@]}" >> "${log_file}" 2>&1 &
  local child_pid=$!
  pids+=( "$child_pid" )
  pid_info["$child_pid"]="${info_label}"

  # Limit concurrent background jobs
  if [ "${#pids[@]}" -ge "${MAX_JOBS}" ]; then
    local pid="${pids[0]}"
    pids=( "${pids[@]:1}" )
    printf 'Waiting for %d...' "$pid"
    if wait "$pid"; then
      echo 'done.'
    else
      echo 'FAILED.'
      ((failed_count++))
      failed_jobs+=( "${pid_info[$pid]}" )
    fi
    unset "pid_info[$pid]"
  fi
}

# Wait for all remaining background jobs in the pool
wait_remaining_steps() {
  for pid in "${pids[@]}"; do
    printf 'Waiting for %d...' "$pid"
    if wait "$pid"; then
      echo 'done.'
    else
      echo 'FAILED.'
      ((failed_count++))
      failed_jobs+=( "${pid_info[$pid]}" )
    fi
    unset "pid_info[$pid]"
  done
  pids=()
}

# Report summary of failed jobs if any
report_failures() {
  if [ "$failed_count" -gt 0 ]; then
    echo "==================================================" >&2
    echo "Warning: $failed_count job(s) failed during execution:" >&2
    for fj in "${failed_jobs[@]}"; do
      echo "  - $fj" >&2
    done
    echo "==================================================" >&2
  fi
}

# Finalize report: optionally combine results, write batch metadata, refresh HTML overview, and signal completion
# Usage: finish_report [combine_mode] [target_report]
#   combine_mode: optional batch/combine-reports.py subcommand (nemesys, nemesys-fms, pca-stats, nemetyl, nemetyl-stats, nemeftr, or none)
finish_report() {
  local combine_mode=""
  local target_report="${report}"
  if [ "$#" -ge 2 ]; then
    combine_mode="$1"
    target_report="$2"
  elif [ "$#" -eq 1 ]; then
    case "$1" in
      nemesys|nemesys-fms|pca-stats|nemetyl|nemetyl-stats|nemeftr|none)
        combine_mode="$1"
        ;;
      *)
        target_report="$1"
        ;;
    esac
  fi

  if [ "${DRY_RUN:-0}" -eq 0 ] && [ -d "${target_report}" ]; then
    if [ -n "${combine_mode}" ] && [ "${combine_mode}" != "none" ] && [ -f "batch/combine-reports.py" ]; then
      uv run batch/combine-reports.py "${combine_mode}" "${target_report}/" || true
    fi

    local commit
    commit=$(git log -1 --format="%h (%d)" 2>/dev/null || echo "unknown")
    local hostname
    hostname=$(hostname 2>/dev/null || echo "unknown")
    local cur_time
    cur_time=$(date -u +"%Y-%m-%d %H:%M:%S UTC")
    {
      echo "# Batch Report Metadata"
      echo ""
      echo "fullCommandLine: $0 ${ORIG_ARGS[*]:-}"
      echo "configFile: ${CONFIG_FILE:-n/a}"
      echo "gitCommit: ${commit}"
      echo "currentTime: ${cur_time}"
      echo "host: ${hostname}"
    } > "${target_report}/run-metadata.md"

    if [ -f "batch/report-overview.py" ]; then
      uv run batch/report-overview.py || true
    fi
  fi
  echo "Report written to folder ${target_report}"
  spd-say "Bin fertig!" 2>/dev/null || true
}
