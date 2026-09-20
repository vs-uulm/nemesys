#!/usr/bin/env bash
#
# NEMEFTR pre
# ===========
#
# Topology plot: template centers of true field types
# Histogram: type-separation per true field type
#
# Histograms used in nemeftr-full

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

prefix="ftrvisualize"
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
    log_file="${report}/${strippedname}_visualize.log"

    printf "[%3d/%-3d] layer=%-4s trace=%s\n" \
      "${idx}" "${total_runs}" "${layer:---}" "${fn}"
    printf "         cmd: uv run scripts/research_visualize_fieldtype_separation.py %s %s >> %s 2>&1\n" \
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

  cmd=( uv run scripts/research_visualize_fieldtype_separation.py )
  [ -n "${layer}" ] && cmd+=( ${layer} )
  cmd+=( "${fn}" )

  bn=$(basename -- "${fn}")
  strippedname="${bn%.*}"
  log_file="${report}/${strippedname}_visualize.log"

  header="=== NEMEFTR Visualize Field Type Separation Run ===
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

finish_report
