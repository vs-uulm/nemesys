#!/usr/bin/env bash
#
# Calls the reference implementation of the field type clustering of segments on similarity without ground truth
# described in our DSN 2022 paper (NEMEFTR-full mode 1). This script iterates the epsilon parameter for clustering
# for evaluation over the configured range.
# The parameters in this script are the same as used in the paper's evaluation.

set -u

show_help() {
  cat <<EOF
Usage: $0 [OPTIONS] [path/to/config.env]

Options:
  -n, --dry-run          Print planned execution matrix and commands without running
  -j, --jobs <NUM>       Maximum number of concurrent jobs (default: nproc or 4)
  -c, --config <FILE>    Batch configuration file (.env)
  -h, --help             Show this help message

Available configurations (in batch/configs/):
EOF
  for f in batch/configs/*.env; do
    if [ -f "$f" ]; then
      desc=$(grep -E '^DESCRIPTION=' "$f" 2>/dev/null | head -n1 | cut -d= -f2- | tr -d '"' || true)
      printf "  %-35s %s\n" "$f" "$desc"
    fi
  done
}

if [ ! -d "src" ] || [ ! -d "reports" ]; then
    echo "Run this script from the project's root folder." >&2
    exit 1
fi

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
      show_help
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

if [ "${#input[@]}" -eq 0 ]; then
    echo "Error: '${CONFIG_FILE}' must define non-empty array for 'input'." >&2
    exit 1
fi

if [ -z "${segmenters+x}" ] || [ "${#segmenters[@]}" -eq 0 ]; then
  segmenters=("nemesys" "zeros")
fi
if [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
  refines=("PCAmocoSF" "nemetyl" "emzcPCAmocoSF")
fi
if [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
  sigmas=("1.2")
fi

if [ -n "${CLI_JOBS}" ]; then
  MAX_JOBS="${CLI_JOBS}"
else
  MAX_JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || echo 4)}"
fi

prefix="cft"

# Calculate total valid runs
total_runs=0
for seg in "${segmenters[@]}"; do
  for ref in "${refines[@]}"; do
    if [[ "${seg}" == "zeros" ]] && [[ ! "${ref}" =~ ^(none|PCA1|PCAmocoSF)$ ]]; then
      continue
    fi
    if [[ "${seg}" == "nemesys" ]] && [[ ! "${ref}" =~ ^(none|original|base|nemetyl|PCA1|PCAmoco|zerocharPCAmocoSF|emzcPCAmocoSF)$ ]]; then
      continue
    fi
    total_runs=$(( total_runs + ${#sigmas[@]} * ${#input[@]} ))
  done
done

# Determine next report directory sequence number
latest_num=$(find reports -maxdepth 1 -type d -name "${prefix}-*-clustering-*" 2>/dev/null \
  | sed -E "s/^.*${prefix}-([0-9]+)-.*$/\1/" \
  | sort -n \
  | tail -1)
cftnpad=$(printf "%03d" "$(( ${latest_num:-244} + 1 ))")
currcomm=$(git log -1 --format="%h" 2>/dev/null || echo "unknown")
report="reports/${prefix}-${cftnpad}-clustering-${currcomm}"

echo "=================================================="
if [ "${DRY_RUN}" -eq 1 ]; then
  echo "MODE               : DRY RUN (no commands will be executed)"
fi
echo "Report Destination : ${report}"
echo "Configuration File : ${CONFIG_FILE}"
[ -n "${DESCRIPTION:-}" ] && echo "Description        : ${DESCRIPTION}"
echo "Inputs (${#input[@]})     : ${input[*]}"
echo "Segmenters (${#segmenters[@]}): ${segmenters[*]}"
echo "Sigmas (${#sigmas[@]})     : ${sigmas[*]}"
echo "Refinements (${#refines[@]}): ${refines[*]}"
echo "Total Runs         : ${total_runs}"
echo "Max Concurrent Jobs: ${MAX_JOBS}"
echo "=================================================="

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  for seg in "${segmenters[@]}"; do
    for ref in "${refines[@]}"; do
      if [[ "${seg}" == "zeros" ]] && [[ ! "${ref}" =~ ^(none|PCA1|PCAmocoSF)$ ]]; then
        continue
      fi
      if [[ "${seg}" == "nemesys" ]] && [[ ! "${ref}" =~ ^(none|original|base|nemetyl|PCA1|PCAmoco|zerocharPCAmocoSF|emzcPCAmocoSF)$ ]]; then
        continue
      fi
      for sig in "${sigmas[@]}"; do
        for fn in "${input[@]}"; do
          layer=""
          endian=""

          case "${fn}" in
            */ari_*)
              layer="-l 1"
              ;;
            */awdl-*|*/au-*|*/wlan-beacons-*)
              layer="-l 2"
              ;;
          esac

          case "${fn}" in
            */awdl-*|*/au-*|*/smb*|*/wlan-beacons-*|*/smbtorture_*)
              endian="-e"
              ;;
          esac

          bn=$(basename -- "${fn}")
          strippedname="${bn%.*}"
          log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

          printf "[%3d/%-3d] seg=%-8s ref=%-18s sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
            "${idx}" "${total_runs}" "${seg}" "${ref}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
          printf "         cmd: uv run scripts/research_nemeftr_cluster-segments_iterate-eps.py -t %s -f %s -s %s %s %s %s >> %s 2>&1\n" \
            "${seg}" "${ref}" "${sig}" "${layer}" "${endian}" "${fn}" "${log_file}"
          ((idx++))
        done
      done
    done
  done
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

mkdir -p "${report}"

# Save exact configuration into report folder for provenance and reproducibility
cp "${CONFIG_FILE}" "${report}/experiment.env"

declare -A pid_info
failed_jobs=()
failed_count=0

for seg in "${segmenters[@]}"; do
  for ref in "${refines[@]}"; do
    if [[ "${seg}" == "zeros" ]] && [[ ! "${ref}" =~ ^(none|PCA1|PCAmocoSF)$ ]]; then
      echo "Notice: ${ref} not suited for zeros segmenter. Skipping."
      continue
    fi
    if [[ "${seg}" == "nemesys" ]] && [[ ! "${ref}" =~ ^(none|original|base|nemetyl|PCA1|PCAmoco|zerocharPCAmocoSF|emzcPCAmocoSF)$ ]]; then
      echo "Notice: ${ref} not suited for nemesys segmenter. Skipping."
      continue
    fi
    for sig in "${sigmas[@]}"; do

      pids=()
      for fn in "${input[@]}"; do
        layer=""
        endian=""

        # Protocol layer matching
        case "${fn}" in
          */ari_*)
            layer="-l 1"
            ;;
          */awdl-*|*/au-*|*/wlan-beacons-*)
            layer="-l 2"
            ;;
        esac

        # Little-endian optimization matching
        case "${fn}" in
          */awdl-*|*/au-*|*/smb*|*/wlan-beacons-*|*/smbtorture_*)
            endian="-e"
            ;;
        esac

        bn=$(basename -- "${fn}")
        strippedname="${bn%.*}"
        log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

        # Prepend execution header to individual log file
        {
          echo "=== NEMEFTR Iterate-EPS Cluster Segments Run ==="
          echo "Trace:       ${fn}"
          echo "Segmenter:   ${seg}"
          echo "Refinement:  ${ref}"
          echo "Sigma:       ${sig}"
          echo "Layer:       ${layer:-default}"
          echo "Endian:      ${endian:-big (default)}"
          echo "Started:     $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
          echo "Command:     uv run scripts/research_nemeftr_cluster-segments_iterate-eps.py -t ${seg} -f ${ref} -s ${sig} ${layer} ${endian} ${fn}"
          echo "================================================"
        } > "${log_file}"

        echo "Starting research_nemeftr_cluster-segments_iterate-eps.py -t ${seg} -f ${ref} -s ${sig} ${layer} ${endian} ${fn} -> $(basename "${log_file}")..."
        # shellcheck disable=SC2086
        uv run scripts/research_nemeftr_cluster-segments_iterate-eps.py -t "${seg}" -f "${ref}" -s "${sig}" ${layer} ${endian} "${fn}" >> "${log_file}" 2>&1 &
        child_pid=$!
        pids+=( "$child_pid" )
        pid_info["$child_pid"]="${fn} (seg=${seg}, ref=${ref}, sig=${sig}) [log: ${log_file}]"

        # Limit concurrent background jobs
        if [ "${#pids[@]}" -ge "${MAX_JOBS}" ]; then
          pid="${pids[0]}"
          pids=( "${pids[@]:1}" )
          printf 'Waiting for %d...' "$pid"
          if wait "$pid"; then
            echo 'done.'
          else
            echo 'FAILED.'
            ((failed_count++))
            failed_jobs+=( "${pid_info[$pid]}" )
          fi
          unset 'pid_info[$pid]'
        fi
      done

      # Wait for remaining jobs in this batch
      for pid in "${pids[@]}"; do
        printf 'Waiting for %d...' "$pid"
        if wait "$pid"; then
          echo 'done.'
        else
          echo 'FAILED.'
          ((failed_count++))
          failed_jobs+=( "${pid_info[$pid]}" )
        fi
        unset 'pid_info[$pid]'
      done
    done
  done
done

if [ "$failed_count" -gt 0 ]; then
  echo "==================================================" >&2
  echo "Warning: $failed_count job(s) failed during execution:" >&2
  for fj in "${failed_jobs[@]}"; do
    echo "  - $fj" >&2
  done
  echo "==================================================" >&2
fi

# Move generated report artifacts into target report directory
mv reports/*.pdf "${report}/" 2>/dev/null || true
for fn in "${input[@]}"; do
    bn=$(basename -- "${fn}")
    strippedname="${bn%.*}"
    mv reports/"${strippedname}" "${report}/" 2>/dev/null || true
done
mv reports/*.csv "${report}/" 2>/dev/null || true

# Post-process cluster statistics
if [ -f "scripts/transform_cluster-statistics.py" ]; then
  uv run scripts/transform_cluster-statistics.py "${report}" 2>/dev/null || true
fi

echo "Report written to folder ${report}"
spd-say "Bin fertig!" 2>/dev/null || true
