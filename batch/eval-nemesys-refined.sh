#!/usr/bin/env bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

if [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ] || [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
  echo "Error: '${CONFIG_FILE}' must define non-empty arrays for 'input', 'sigmas', and 'refines'." >&2
  exit 1
fi

prefix="nemesys"
total_runs=$(( ${#refines[@]} * ${#sigmas[@]} * ${#input[@]} ))

init_output_dir "${prefix}" "${prefix}-*-refinement-*" 499 "refinement"

print_banner \
  "Sigmas (${#sigmas[@]})     : ${sigmas[*]}" \
  "Refinements (${#refines[@]}): ${refines[*]}"

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  for ref in "${refines[@]}"; do
    for sig in "${sigmas[@]}"; do
      for fn in "${input[@]}"; do
        layer=$(get_trace_layer "${fn}")
        endian=$(get_trace_endian "${fn}")

        bn=$(basename -- "${fn}")
        strippedname="${bn%.*}"
        log_file="${report}/${strippedname}_${ref}_s${sig}.log"

        printf "[%3d/%-3d] ref=%-18s sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
          "${idx}" "${total_runs}" "${ref}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
        printf "         cmd: uv run scripts/research_nemesys_pca-refinement.py -s %s %s %s -f %s %s >> %s 2>&1\n" \
          "${sig}" "${layer}" "${endian}" "${ref}" "${fn}" "${log_file}"
        ((idx++))\
      done
    done
  done
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

setup_traps

for ref in "${refines[@]}"; do
  for sig in "${sigmas[@]}"; do
    for fn in "${input[@]}"; do
      layer=$(get_trace_layer "${fn}")
      endian=$(get_trace_endian "${fn}")

      cmd=( uv run scripts/research_nemesys_pca-refinement.py -s "${sig}" )
      [ -n "${layer}" ] && cmd+=( ${layer} )
      [ -n "${endian}" ] && cmd+=( ${endian} )
      cmd+=( -f "${ref}" "${fn}" )

      bn=$(basename -- "${fn}")
      strippedname="${bn%.*}"
      log_file="${report}/${strippedname}_${ref}_s${sig}.log"

      header="=== NEMESYS Evaluation Run ===
Trace:       ${fn}
Refinement:  ${ref}
Sigma:       ${sig}
Layer:       ${layer:-default}
Endian:      ${endian:-big (default)}"

      execute_step "${log_file}" "${fn} (ref=${ref}, sig=${sig}) [log: ${log_file}]" "${header}" "${cmd[@]}"
    done

    wait_remaining_steps
  done
done

report_failures

# Move generated report artifacts into target report directory
mv reports/*.pdf "${report}/" 2>/dev/null || true
for fn in "${input[@]}"; do
  bn=$(basename -- "${fn}")
  strippedname="${bn%.*}"
  mv reports/"${strippedname}" "${report}/" 2>/dev/null || true
done

# Combine PCA refinement condition statistics into a single "...-combined.csv"
if [ -x "scripts/transform_combine-stats.sh" ]; then
  scripts/transform_combine-stats.sh "${report}"
elif [ -f "scripts/transform_combine-stats.py" ]; then
  uv run scripts/transform_combine-stats.py "${report}"
fi

# Combine all ScoreStatistics into one file with a sheet for each trace in an xls file
if [ -f "scripts/transform_combine-nemesys-fms.py" ]; then
  uv run scripts/transform_combine-nemesys-fms.py "${report}/"
fi

finish_report
