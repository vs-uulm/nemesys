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

segmenters=( "${segmenters[@]:-nemesys}" )

prefix="nemetyl"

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

init_output_dir "${prefix}" "${prefix}-*-clustering-*" 413 "clustering"

print_banner \
  "Segmenters (${#segmenters[@]}): ${segmenters[*]}" \
  "Sigmas (${#sigmas[@]})     : ${sigmas[*]}" \
  "Refinements (${#refines[@]}): ${refines[*]}"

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
          layer=$(get_trace_layer "${fn}")
          endian=$(get_trace_endian "${fn}")

          bn=$(basename -- "${fn}")
          strippedname="${bn%.*}"
          log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

          printf "[%3d/%-3d] seg=%-8s ref=%-18s sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
            "${idx}" "${total_runs}" "${seg}" "${ref}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
          printf "         cmd: uv run scripts/research_nemetyl_align-segments.py -t %s -f %s -s %s %s %s %s >> %s 2>&1\n" \
            "${seg}" "${ref}" "${sig}" "${layer}" "${endian}" "${fn}" "${log_file}"
          ((idx++))\
        done
      done
    done
  done
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

setup_traps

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

      for fn in "${input[@]}"; do
        layer=$(get_trace_layer "${fn}")
        endian=$(get_trace_endian "${fn}")

        cmd=( uv run scripts/research_nemetyl_align-segments.py -t "${seg}" -f "${ref}" -s "${sig}" )
        [ -n "${layer}" ] && cmd+=( ${layer} )
        [ -n "${endian}" ] && cmd+=( ${endian} )
        cmd+=( "${fn}" )

        bn=$(basename -- "${fn}")
        strippedname="${bn%.*}"
        log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

        header="=== NEMETYL Message Type Evaluation Run ===
Trace:       ${fn}
Segmenter:   ${seg}
Refinement:  ${ref}
Sigma:       ${sig}
Layer:       ${layer:-default}
Endian:      ${endian:-big (default)}"

        execute_step "${log_file}" "${fn} (seg=${seg}, ref=${ref}, sig=${sig}) [log: ${log_file}]" "${header}" "${cmd[@]}"
      done

      wait_remaining_steps
    done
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
mv reports/*.csv "${report}/" 2>/dev/null || true

# Combine NEMETYL cluster statistics into a single overall spreadsheet if available
if [ -f "scripts/transform_combine-nemetyl-results.py" ]; then
  uv run scripts/transform_combine-nemetyl-results.py "${report}" 2>/dev/null || true
fi

finish_report
