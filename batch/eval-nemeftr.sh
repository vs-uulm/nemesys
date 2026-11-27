#!/usr/bin/env bash
#
# Unified batch evaluation runner for NEMEFTR (DSN 2022).
#
# Consolidates the former standalone batch/eval-nemeftr-*.sh scripts into a single
# configuration-driven runner delegating to scripts/nemeftr_eval.py.
#
# Evaluation parameters are driven by the loaded .env configuration file:
#   input=( ... )            Required. Array of PCAP/PCAPNG trace paths.
#   MODE="cluster"           Optional: "cluster" (default: NEMEFTR-full mode 1),
#                            "cluster-eps" (epsilon grid search over inferred segments),
#                            "true-fields" (optimal-segmentation ground-truth baseline),
#                            "true-fields-eps" (epsilon grid search over true fields),
#                            or "visualize" (topology & 1NN field-type separation plots).
#   segmenters=( ... )       Optional (cluster/cluster-eps): default ( nemesys zeros ).
#                            Supported: nemesys, zeros, 4bytesfixed.
#   sigmas=( ... )           Optional (cluster/cluster-eps): default ( 1.2 ).
#   refines=( ... )          Optional (cluster/cluster-eps): default ( nemetyl PCAmocoSF emzcPCAmocoSF ).
#   USE_LITTLE_ENDIAN="auto" Optional (cluster/cluster-eps): "auto" (default: per-trace -e for nemesys,
#                            disabled for zeros/4bytesfixed), "1"/"true" (always auto-detect per trace),
#                            or "0"/"false" (disable -e).
#   REPORT_PREFIX            Optional: default "cft" (cluster/cluster-eps), "tft" (true-fields*),
#                            or "ftrvisualize" (visualize).
#   REPORT_KIND              Optional: auto-derived ("clustering", "clustering-eps", or "visualize").
#   REPORT_SEQ_BASE          Optional: auto-derived per mode (351, 244, 349, 199).
#   EXTRA_ARGS=( ... )       Optional: extra flags forwarded to scripts/nemeftr_eval.py.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

MODE="${MODE:-cluster}"
USE_LITTLE_ENDIAN="${USE_LITTLE_ENDIAN:-auto}"

case "${MODE}" in
  cluster|cluster-eps|true-fields|true-fields-eps|visualize)
    ;;
  *)
    echo "Error: Unsupported MODE='${MODE}' in '${CONFIG_FILE}'. Expected cluster, cluster-eps, true-fields, true-fields-eps, or visualize." >&2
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

is_segment_mode=0
case "${MODE}" in
  cluster|cluster-eps)
    is_segment_mode=1
    ;;
esac

# Default report naming and post-processing per mode
case "${MODE}" in
  cluster)
    prefix="${REPORT_PREFIX:-cft}"
    kind="${REPORT_KIND:-clustering}"
    seq_base="${REPORT_SEQ_BASE:-351}"
    combine_mode="nemeftr"
    ;;
  cluster-eps)
    prefix="${REPORT_PREFIX:-cft}"
    kind="${REPORT_KIND:-clustering-eps}"
    seq_base="${REPORT_SEQ_BASE:-244}"
    combine_mode="nemeftr"
    ;;
  true-fields)
    prefix="${REPORT_PREFIX:-tft}"
    kind="${REPORT_KIND:-clustering}"
    seq_base="${REPORT_SEQ_BASE:-349}"
    combine_mode="nemeftr"
    ;;
  true-fields-eps)
    prefix="${REPORT_PREFIX:-tft}"
    kind="${REPORT_KIND:-clustering-eps}"
    seq_base="${REPORT_SEQ_BASE:-199}"
    combine_mode="nemeftr"
    ;;
  visualize)
    prefix="${REPORT_PREFIX:-ftrvisualize}"
    kind="${REPORT_KIND:-visualize}"
    seq_base="${REPORT_SEQ_BASE:-199}"
    combine_mode="none"
    ;;
esac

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
    4bytesfixed)
      seg_refines=( "none" )
      seg_sigmas=( "na" )
      ;;
  esac
}

# Build the exact command array for segment-based modes (cluster, cluster-eps)
build_segment_cmd() {
  local seg="$1"
  local ref="$2"
  local sig="$3"
  local layer="$4"
  local endian="$5"
  local out_dir="$6"
  local fn="$7"

  cmd=( uv run scripts/nemeftr_eval.py "${MODE}" -t "${seg}" )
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

# Build the exact command array for trace-only modes (true-fields, true-fields-eps, visualize)
build_trace_cmd() {
  local layer="$1"
  local out_dir="$2"
  local fn="$3"

  cmd=( uv run scripts/nemeftr_eval.py "${MODE}" )
  [ -n "${layer}" ] && cmd+=( ${layer} )
  cmd+=( -o "${out_dir}" )
  if [ -n "${EXTRA_ARGS+x}" ] && [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    cmd+=( "${EXTRA_ARGS[@]}" )
  fi
  cmd+=( "${fn}" )
}

if [ "${is_segment_mode}" -eq 1 ]; then
  if [ -z "${segmenters+x}" ] || [ "${#segmenters[@]}" -eq 0 ]; then
    segmenters=( nemesys zeros )
  fi
  if [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
    refines=( nemetyl PCAmocoSF emzcPCAmocoSF )
  fi
  if [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
    sigmas=( 1.2 )
  fi

  for seg in "${segmenters[@]}"; do
    case "${seg}" in
      nemesys|zeros|4bytesfixed)
        ;;
      *)
        echo "Error: Unsupported segmenter '${seg}' in '${CONFIG_FILE}'. Expected nemesys, zeros, or 4bytesfixed." >&2
        exit 1
        ;;
    esac
  done

  total_runs=0
  for seg in "${segmenters[@]}"; do
    resolve_segmenter_params "${seg}" 0
    total_runs=$(( total_runs + ${#seg_refines[@]} * ${#seg_sigmas[@]} * ${#input[@]} ))
  done

  if [ "${total_runs}" -eq 0 ]; then
    echo "Error: No valid (segmenter, refinement, sigma) combinations remain for '${CONFIG_FILE}'." >&2
    exit 1
  fi
else
  total_runs=${#input[@]}
fi

init_output_dir "${prefix}" "${prefix}-*-${kind}-*" "${seq_base}" "${kind}"

if [ "${is_segment_mode}" -eq 1 ]; then
  print_banner \
    "Mode               : ${MODE}" \
    "Segmenters (${#segmenters[@]}): ${segmenters[*]}" \
    "Sigmas (${#sigmas[@]})     : ${sigmas[*]}" \
    "Refinements (${#refines[@]}): ${refines[*]}"
else
  print_banner \
    "Mode               : ${MODE}"
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  echo ""
  echo "Planned Execution Matrix:"
  idx=1
  if [ "${is_segment_mode}" -eq 1 ]; then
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

            build_segment_cmd "${seg}" "${ref}" "${sig}" "${layer}" "${endian}" "${trace_out}" "${fn}"

            printf "[%3d/%-3d] seg=%-11s ref=%-18s sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
              "${idx}" "${total_runs}" "${seg}" "${ref}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
            printf "         cmd: %s >> %s 2>&1\n" "${cmd[*]}" "${log_file}"
            ((idx++))
          done
        done
      done
    done
  else
    for fn in "${input[@]}"; do
      layer=$(get_trace_layer "${fn}")

      bn=$(basename -- "${fn}")
      strippedname="${bn%.*}"
      trace_out="${report}/${strippedname}"
      log_file="${report}/${strippedname}_${MODE}.log"

      build_trace_cmd "${layer}" "${trace_out}" "${fn}"

      printf "[%3d/%-3d] mode=%-15s layer=%-4s trace=%s\n" \
        "${idx}" "${total_runs}" "${MODE}" "${layer:---}" "${fn}"
      printf "         cmd: %s >> %s 2>&1\n" "${cmd[*]}" "${log_file}"
      ((idx++))
    done
  fi
  echo ""
  echo "Dry run complete. 0 commands executed."
  exit 0
fi

setup_traps

if [ "${is_segment_mode}" -eq 1 ]; then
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

          build_segment_cmd "${seg}" "${ref}" "${sig}" "${layer}" "${endian}" "${trace_out}" "${fn}"

          header="=== NEMEFTR Field Type Evaluation Run ===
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
else
  for fn in "${input[@]}"; do
    layer=$(get_trace_layer "${fn}")

    bn=$(basename -- "${fn}")
    strippedname="${bn%.*}"
    trace_out="${report}/${strippedname}"
    log_file="${report}/${strippedname}_${MODE}.log"

    build_trace_cmd "${layer}" "${trace_out}" "${fn}"

    header="=== NEMEFTR Field Type Evaluation Run ===
Mode:        ${MODE}
Trace:       ${fn}
Layer:       ${layer:-default}"

    execute_step "${log_file}" "${fn} (mode=${MODE}) [log: ${log_file}]" "${header}" "${cmd[@]}"
  done

  wait_remaining_steps
fi

report_failures

# Collect any fallback diagnostic PDF emitted to the global reports folde
if [ -f "reports/knee-exception.pdf" ]; then
  mv "reports/knee-exception.pdf" "${report}/" 2>/dev/null || true
fi

finish_report "${combine_mode}"
