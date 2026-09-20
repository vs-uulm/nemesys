#!/usr/bin/env bash
#
# Calls the reference implementation of the field type clustering of segments on similarity without ground truth
# described in our DSN 2022 paper (NEMEFTR-full mode 1). This script iterates the epsilon parameter for clustering
# for evaluation over the configured range.
# The parameters in this script are the same as used in the paper's evaluation.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

if [ -z "${segmenters+x}" ] || [ "${#segmenters[@]}" -eq 0 ]; then
  segmenters=("nemesys" "zeros")
fi
if [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
  refines=("PCAmocoSF" "nemetyl" "emzcPCAmocoSF")
fi
if [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
  sigmas=("1.2")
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

init_output_dir "${prefix}" "${prefix}-*-clustering-*" 244 "clustering"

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

        cmd=( uv run scripts/research_nemeftr_cluster-segments_iterate-eps.py -t "${seg}" -f "${ref}" -s "${sig}" )
        [ -n "${layer}" ] && cmd+=( ${layer} )
        [ -n "${endian}" ] && cmd+=( ${endian} )
        cmd+=( "${fn}" )

        bn=$(basename -- "${fn}")
        strippedname="${bn%.*}"
        log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

        header="=== NEMEFTR Iterate-EPS Cluster Segments Run ===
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

# Post-process cluster statistics
if [ -f "scripts/transform_cluster-statistics.py" ]; then
  uv run scripts/transform_cluster-statistics.py "${report}" 2>/dev/null || true
fi

finish_report
