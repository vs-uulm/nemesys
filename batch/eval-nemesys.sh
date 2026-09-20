#!/usr/bin/env bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

if [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
  echo "Error: '${CONFIG_FILE}' must define a non-empty array for 'sigmas'." >&2
  exit 1
fi

prefix="nemesys"
total_runs=$(( ${#sigmas[@]} * ${#input[@]} ))

init_output_dir "${prefix}" "${prefix}-*-original-*" 199 "original"

print_banner "Sigmas (${#sigmas[@]})     : ${sigmas[*]}"

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  for sig in "${sigmas[@]}"; do
    for fn in "${input[@]}"; do
      layer=$(get_trace_layer "${fn}")
      endian=$(get_trace_endian "${fn}")

      bn=$(basename -- "${fn}")
      strippedname="${bn%.*}"
      log_file="${report}/${strippedname}_s${sig}.log"

      printf "[%3d/%-3d] sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
        "${idx}" "${total_runs}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
      printf "         cmd: uv run scripts/research_nemesys_fms.py -s %s %s %s %s >> %s 2>&1\n" \
        "${sig}" "${layer}" "${endian}" "${fn}" "${log_file}"
      ((idx++))
    done
  done
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

setup_traps

for sig in "${sigmas[@]}"; do
  for fn in "${input[@]}"; do
    layer=$(get_trace_layer "${fn}")
    endian=$(get_trace_endian "${fn}")

    cmd=( uv run scripts/research_nemesys_fms.py -s "${sig}" )
    [ -n "${layer}" ] && cmd+=( ${layer} )
    [ -n "${endian}" ] && cmd+=( ${endian} )
    cmd+=( "${fn}" )

    bn=$(basename -- "${fn}")
    strippedname="${bn%.*}"
    log_file="${report}/${strippedname}_s${sig}.log"

    header="=== NEMESYS FMS Evaluation Run ===
Trace:       ${fn}
Sigma:       ${sig}
Layer:       ${layer:-default (top)}
Endian:      ${endian:-big (default)}"

    execute_step "${log_file}" "${fn} (sig=${sig}) [log: ${log_file}]" "${header}" "${cmd[@]}"
  done

  wait_remaining_steps
done

report_failures

# Move generated report artifacts into target report directory
mv reports/*.pdf "${report}/" 2>/dev/null || true
for fn in "${input[@]}"; do
  bn=$(basename -- "${fn}")
  strippedname="${bn%.*}"
  mv reports/"${strippedname}" "${report}/" 2>/dev/null || true
done

# Combine all ScoreStatistics into one file with a sheet for each trace in an xls file if script exists
if [ -f "reports/combine-nemesys-fms.py" ] && [ -s "reports/combine-nemesys-fms.py" ]; then
  uv run reports/combine-nemesys-fms.py "${report}/"
fi

finish_report
