#!/usr/bin/env bash

if [ ! -d "src" ] || [ ! -d "reports" ]; then
    echo "Run this script from the project's root folder." >&2
    exit 1
fi

# Load batch configuration
CONFIG_FILE="${1:-batch/configs/default.env}"
if [ ! -f "${CONFIG_FILE}" ]; then
    echo "Error: Configuration file '${CONFIG_FILE}' not found." >&2
    echo "Usage: $0 [path/to/config.env]" >&2
    exit 1
fi

source "${CONFIG_FILE}"

if [ "${#input[@]}" -eq 0 ] || [ "${#sigmas[@]}" -eq 0 ] || [ "${#refines[@]}" -eq 0 ]; then
    echo "Error: '${CONFIG_FILE}' must define non-empty arrays for 'input', 'sigmas', and 'refines'." >&2
    exit 1
fi

MAX_JOBS=${MAX_JOBS:-$(nproc 2>/dev/null || echo 4)}
prefix="nemesys"

# Determine next report directory sequence numbe
latest_num=$(find reports -maxdepth 1 -type d -name "${prefix}-*-refinement-*" 2>/dev/null \
  | sed -E "s/^.*${prefix}-([0-9]+)-.*$/\1/" \
  | sort -n \
  | tail -1)
cftnpad=$(printf "%03d" "$(( ${latest_num:-499} + 1 ))")
currcomm=$(git log -1 --format="%h")
report="reports/${prefix}-${cftnpad}-refinement-${currcomm}"
mkdir -p "${report}"

# Save exact configuration into report folder for provenance and reproducibility
cp "${CONFIG_FILE}" "${report}/experiment.env"

echo "=================================================="
echo "Report Destination : ${report}"
echo "Configuration File : ${CONFIG_FILE}"
[ -n "${DESCRIPTION:-}" ] && echo "Description        : ${DESCRIPTION}"
echo "Inputs (${#input[@]})     : ${input[*]}"
echo "Sigmas             : ${sigmas[*]}"
echo "Refinement Methods : ${refines[*]}"
echo "Max Concurrent Jobs: ${MAX_JOBS}"
echo "=================================================="

failed_count=0

for ref in "${refines[@]}" ; do
  for sig in "${sigmas[@]}" ; do

    pids=()
    for fn in "${input[@]}" ; do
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

      # Little-endian optimization matching (see nemesys-le-compare.ods)
      case "${fn}" in
        */awdl-*|*/au-*|*/smb*|*/wlan-beacons-*|*/smbtorture_*)
          endian="-e"
          ;;
      esac

      bn=$(basename -- "${fn}")
      strippedname="${bn%.*}"
      echo "Starting nemesys_pca-refinement.py -s ${sig} ${layer} ${endian} -f ${ref} ${fn}..."
      uv run scripts/nemesys_pca-refinement.py -s "${sig}" ${layer} ${endian} -f "${ref}" "${fn}" >> "${report}/${strippedname}.log" 2>&1 &
      pids+=( $! )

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
        fi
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
      fi
    done
  done
done

if [ "$failed_count" -gt 0 ]; then
  echo "Warning: $failed_count job(s) failed during execution." >&2
fi

# Move generated report artifacts into target report directory
mv reports/*.pdf "${report}/" 2>/dev/null
for fn in "${input[@]}"; do
    bn=$(basename -- "${fn}")
    strippedname="${bn%.*}"
    mv reports/"${strippedname}" "${report}/" 2>/dev/null
done

# Combine PCA refinement condition statistics into a single "...-combined.csv"
(
  cd "${report}/" || exit 1
  ln -sf ../combine-stats.sh .
  ./combine-stats.sh
)

# Combine all ScoreStatistics into one file with a sheet for each trace in an xls file
uv run reports/combine-nemesys-fms.py "${report}/"

echo "Report written to folder ${report}"
spd-say "Bin fertig!" 2>/dev/null || true
