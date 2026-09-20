#!/usr/bin/env bash
#
# Calls the reference implementation of the field type clustering of segments on similarity with ground truth
# described in our DSN 2022 paper (NEMEFTR: Optimal-segmentation baseline). This script iterates the epsilon parameter
# for clustering for evaluation over the configured range. The parameters in this script are
# the same as used in the paper's evaluation.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

prefix="tft"
total_runs=${#input[@]}

init_output_dir "${prefix}" "${prefix}-*-clustering-*" 199 "clustering"

print_banner

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  for fn in "${input[@]}"; do
    layer=$(get_trace_layer "${fn}")

    bn=$(basename -- "${fn}")
    strippedname="${bn%.*}"
    log_file="${report}/${strippedname}_truefield_iterateeps.log"

    printf "[%3d/%-3d] layer=%-4s trace=%s\n" \
      "${idx}" "${total_runs}" "${layer:---}" "${fn}"
    printf "         cmd: uv run scripts/research_nemeftr_cluster-true-fields_iterate-eps.py %s %s >> %s 2>&1\n" \
      "${layer}" "${fn}" "${log_file}"
    ((idx++))
  done
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

setup_traps

for fn in "${input[@]}"; do
  layer=$(get_trace_layer "${fn}")

  cmd=( uv run scripts/research_nemeftr_cluster-true-fields_iterate-eps.py )
  [ -n "${layer}" ] && cmd+=( ${layer} )
  cmd+=( "${fn}" )

  bn=$(basename -- "${fn}")
  strippedname="${bn%.*}"
  log_file="${report}/${strippedname}_truefield_iterateeps.log"

  header="=== NEMEFTR True Field Iterate-EPS Clustering Run ===
Trace:       ${fn}
Layer:       ${layer:-default}"

  execute_step "${log_file}" "${fn} [log: ${log_file}]" "${header}" "${cmd[@]}"
done

wait_remaining_steps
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
