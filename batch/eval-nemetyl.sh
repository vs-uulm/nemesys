#!/usr/bin/env bash
#
# Unified batch evaluation runner for NEMETYL (INFOCOM 2020).
#
# Evaluation parameters are driven by the loaded .env configuration file:
#   input=( ... )            Required. Array of PCAP/PCAPNG trace paths.
#   MODE="full"              Optional: "full" (default: clustering + splitting + merging)
#                            or "meta-merge" (hierarchical cluster-of-clusters merging).
#   segmenters=( ... )       Optional: array of segmenters (default: ( nemesys )).
#                            Supported: nemesys, zeros, tshark, 4bytesfixed.
#   sigmas=( ... )           Required if 'nemesys' is in segmenters; optional otherwise.
#   refines=( ... )          Required if 'nemesys' or 'zeros' is in segmenters; optional otherwise.
#   USE_LITTLE_ENDIAN="auto" Optional: "auto" (default: per-trace -e for nemesys, disabled for
#                            zeros/tshark/4bytesfixed), "1"/"true" (always auto-detect per trace),
#                            or "0"/"false" (disable -e).
#   REPORT_PREFIX            Optional: default "nemetyl".
#   REPORT_KIND              Optional: auto-derived ("clustering" for full, "meta-merge" for meta-merge).
#   REPORT_SEQ_BASE          Optional: default 413.
#   EXTRA_ARGS=( ... )       Optional: extra flags forwarded to scripts/nemetyl_eval.py.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

MODE="${MODE:-full}"
USE_LITTLE_ENDIAN="${USE_LITTLE_ENDIAN:-auto}"
if [ -z "${segmenters+x}" ] || [ "${#segmenters[@]}" -eq 0 ]; then
  segmenters=( nemesys )
fi

case "${MODE}" in
  full|meta-merge)
    ;;
  *)
    echo "Error: Unsupported MODE='${MODE}' in '${CONFIG_FILE}'. Expected 'full' or 'meta-merge'." >&2
    exit 1
    ;;
esac

case "${USE_LITTLE_ENDIAN}" in
  auto|0|1|true|false|yes|no|on|off)
    ;;
  *)
    echo "Error: Unsupported USE_LITTLE_ENDIAN='${USE_LITTLE_ENDIAN}' in '${CONFIG_FILE}'. Expected auto, 1/true, or 0/false." >&2
    exit 1
    ;;
esac

needs_sigma=0
needs_refine=0
for seg in "${segmenters[@]}"; do
  case "${seg}" in
    nemesys)
      needs_sigma=1
      needs_refine=1
      ;;
    zeros)
      needs_refine=1
      ;;
    tshark|4bytesfixed)
      ;;
    *)
      echo "Error: Unsupported segmenter '${seg}' in '${CONFIG_FILE}'. Expected nemesys, zeros, tshark, or 4bytesfixed." >&2
      exit 1
      ;;
  esac
done

if [ "${needs_sigma}" -eq 1 ]; then
  if [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
    echo "Error: '${CONFIG_FILE}' must define a non-empty array for 'sigmas' when using segmenter 'nemesys'." >&2
    exit 1
  fi
elif [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
  sigmas=( "na" )
fi

if [ "${needs_refine}" -eq 1 ]; then
  if [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
    echo "Error: '${CONFIG_FILE}' must define a non-empty array for 'refines' when using segmenter 'nemesys' or 'zeros'." >&2
    exit 1
  fi
elif [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
  refines=( "none" )
fi

NEMESYS_REFINE_RE='^(none|original|base|zero|nemetyl|PCA1|PCA|PCAmoco|PCAmocoSF|zeroPCA|zerocharPCAmoco|zerocharPCAmocoSF|emzcPCAmocoSF)$'
ZEROS_REFINE_RE='^(none|original|base|zero|nemetyl|PCA1|PCA|PCAmoco|PCAmocoSF|zeroPCA|zerocharPCAmoco|zerocharPCAmocoSF|emzcPCAmocoSF)$'

# Resolve little-endian flag: auto enables per-trace -e only for nemesys
resolve_endian_flag() {
  local seg="$1"
  local fn="$2"
  case "${USE_LITTLE_ENDIAN}" in
    0|false|no|off)
      echo ""
      ;;
    1|true|yes|on)
      get_trace_endian "${fn}"
      ;;
    auto)
      if [ "${seg}" = "nemesys" ]; then
        get_trace_endian "${fn}"
      else
        echo ""
      fi
      ;;
  esac
}

# Populate seg_refines and seg_sigmas arrays with only applicable parameter combinations for seg
resolve_segmenter_params() {
  local seg="$1"
  local warn="${2:-0}"
  seg_refines=()
  seg_sigmas=()

  case "${seg}" in
    nemesys)
      for ref in "${refines[@]}"; do
        if [[ "${ref}" =~ ${NEMESYS_REFINE_RE} ]]; then
          seg_refines+=( "${ref}" )
        elif [ "${warn}" -eq 1 ]; then
          echo "Notice: refinement '${ref}' is not suited for 'nemesys' segmenter. Skipping."
        fi
      done
      seg_sigmas=( "${sigmas[@]}" )
      ;;
    zeros)
      for ref in "${refines[@]}"; do
        if [[ "${ref}" =~ ${ZEROS_REFINE_RE} ]]; then
          seg_refines+=( "${ref}" )
        elif [ "${warn}" -eq 1 ]; then
          echo "Notice: refinement '${ref}' is not suited for 'zeros' segmenter. Skipping."
        fi
      done
      seg_sigmas=( "na" )
      ;;
    tshark|4bytesfixed)
      seg_refines=( "none" )
      seg_sigmas=( "na" )
      ;;
  esac
}

# Build the exact command array for both dry-run display and execution
build_eval_cmd() {
  local seg="$1"
  local ref="$2"
  local sig="$3"
  local layer="$4"
  local endian="$5"
  local out_dir="$6"
  local fn="$7"

  cmd=( uv run scripts/nemetyl_eval.py "${MODE}" -t "${seg}" )
  if [ "${seg}" = "nemesys" ] && [ "${sig}" != "na" ]; then
    cmd+=( -s "${sig}" )
  fi
  if [ "${seg}" = "nemesys" ] || [ "${seg}" = "zeros" ]; then
    cmd+=( -f "${ref}" )
  fi
  [ -n "${layer}" ] && cmd+=( ${layer} )
  [ -n "${endian}" ] && cmd+=( ${endian} )
  cmd+=( -o "${out_dir}" )
  if [ -n "${EXTRA_ARGS+x}" ] && [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    cmd+=( "${EXTRA_ARGS[@]}" )
  fi
  cmd+=( "${fn}" )
}

# Calculate total valid runs across the deduplicated parameter matrix
total_runs=0
for seg in "${segmenters[@]}"; do
  resolve_segmenter_params "${seg}" 0
  total_runs=$(( total_runs + ${#seg_refines[@]} * ${#seg_sigmas[@]} * ${#input[@]} ))
done

if [ "${total_runs}" -eq 0 ]; then
  echo "Error: No valid (segmenter, refinement, sigma) combinations remain for '${CONFIG_FILE}'." >&2
  exit 1
fi

prefix="${REPORT_PREFIX:-nemetyl}"
if [ "${MODE}" = "meta-merge" ]; then
  kind="${REPORT_KIND:-meta-merge}"
  combine_mode="nemetyl-stats"
else
  kind="${REPORT_KIND:-clustering}"
  combine_mode="nemetyl"
fi
seq_base="${REPORT_SEQ_BASE:-413}"

init_output_dir "${prefix}" "${prefix}-*-${kind}-*" "${seq_base}" "${kind}"

print_banner \
  "Mode               : ${MODE}" \
  "Segmenters (${#segmenters[@]}): ${segmenters[*]}" \
  "Sigmas (${#sigmas[@]})     : ${sigmas[*]}" \
  "Refinements (${#refines[@]}): ${refines[*]}"

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  for seg in "${segmenters[@]}"; do
    resolve_segmenter_params "${seg}" 0
    for ref in "${seg_refines[@]}"; do
      for sig in "${seg_sigmas[@]}"; do
        for fn in "${input[@]}"; do
          layer=$(get_trace_layer "${fn}")
          endian=$(resolve_endian_flag "${seg}" "${fn}")

          bn=$(basename -- "${fn}")
          strippedname="${bn%.*}"
          trace_out="${report}/${strippedname}"
          log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

          build_eval_cmd "${seg}" "${ref}" "${sig}" "${layer}" "${endian}" "${trace_out}" "${fn}"

          printf "[%3d/%-3d] seg=%-8s ref=%-18s sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
            "${idx}" "${total_runs}" "${seg}" "${ref}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
          printf "         cmd: %s >> %s 2>&1\n" "${cmd[*]}" "${log_file}"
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
  resolve_segmenter_params "${seg}" 1
  for ref in "${seg_refines[@]}"; do
    for sig in "${seg_sigmas[@]}"; do
      for fn in "${input[@]}"; do
        layer=$(get_trace_layer "${fn}")
        endian=$(resolve_endian_flag "${seg}" "${fn}")

        bn=$(basename -- "${fn}")
        strippedname="${bn%.*}"
        trace_out="${report}/${strippedname}"
        log_file="${report}/${strippedname}_${seg}_${ref}_s${sig}.log"

        build_eval_cmd "${seg}" "${ref}" "${sig}" "${layer}" "${endian}" "${trace_out}" "${fn}"

        header="=== NEMETYL Message Type Evaluation Run ===
Mode:        ${MODE}
Trace:       ${fn}
Segmenter:   ${seg}
Refinement:  ${ref}
Sigma:       ${sig}
Layer:       ${layer:-default}
Endian:      ${endian:-big (default)}"

        execute_step "${log_file}" "${fn} (mode=${MODE}, seg=${seg}, ref=${ref}, sig=${sig}) [log: ${log_file}]" "${header}" "${cmd[@]}"
      done

      wait_remaining_steps
    done
  done
done

report_failures

# Collect any fallback diagnostic PDF emitted to the global reports folder
if [ -f "reports/knee-exception.pdf" ]; then
  mv "reports/knee-exception.pdf" "${report}/" 2>/dev/null || true
fi

finish_report "${combine_mode}"
