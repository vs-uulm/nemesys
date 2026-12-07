#!/usr/bin/env bash
#
# Unified batch evaluation runner for NEMESYS / NEMEPCA / NEMEZERO.
#
# Evaluation parameters are driven by the loaded .env configuration file:
#   input=( ... )            Required. Array of PCAP/PCAPNG trace paths.
#   sigmas=( ... )           Required for MODE=full + TOKENIZER=nemesys and MODE=direct + ANALYZER=bcdg;
#                            optional/ignored for TOKENIZER=zeros (and other non-nemesys tokenizers)
#                            or MODE=direct + ANALYZER=value-variance.
#   refines=( ... )          Required for MODE=full; optional for MODE=direct (defaults to
#                            'original' for bcdg or 'char' for value-variance).
#   MODE="full"              Optional: "full" (default, cached pipeline) or "direct" (single-pass).
#   TOKENIZER="nemesys"      Optional (MODE=full): "nemesys" (default), "zeros", etc.
#   ANALYZER="bcdg"          Optional (MODE=direct): "bcdg" (default) or "value-variance".
#   USE_LITTLE_ENDIAN="auto" Optional: "auto" (default: per-trace for nemesys/bcdg,
#                            disabled for zeros), "1"/"true" (enable auto-detect),
#                            or "0"/"false" (disable -e).
#   REPORT_PREFIX            Optional: auto-derived ("zeropca" for zeros, else "nemesys").
#   REPORT_KIND              Optional: auto-derived ("direct" for direct, else "refinement").
#   REPORT_SEQ_BASE          Optional: auto-derived (199 direct, 349 zeros, 499 full).
#   EXTRA_ARGS=( ... )       Optional: extra flags forwarded to scripts/nemesys_eval.py.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch/common.sh
source "${SCRIPT_DIR}/common.sh"

parse_common_flags "$@"

MODE="${MODE:-full}"
TOKENIZER="${TOKENIZER:-nemesys}"
ANALYZER="${ANALYZER:-bcdg}"
USE_LITTLE_ENDIAN="${USE_LITTLE_ENDIAN:-auto}"

case "${MODE}" in
  full|direct)
    ;;
  *)
    echo "Error: Unsupported MODE='${MODE}' in '${CONFIG_FILE}'. Expected 'full' or 'direct'." >&2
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

uses_sigma=1
if [ "${MODE}" = "direct" ] && [ "${ANALYZER}" = "value-variance" ]; then
  uses_sigma=0
elif [ "${MODE}" = "full" ] && [ "${TOKENIZER}" != "nemesys" ]; then
  uses_sigma=0
fi

if [ "${uses_sigma}" -eq 0 ]; then
  if [ -n "${sigmas+x}" ] && [ "${#sigmas[@]}" -gt 0 ] && ! { [ "${#sigmas[@]}" -eq 1 ] && [ "${sigmas[0]}" = "na" ]; }; then
    if [ "${MODE}" = "full" ]; then
      echo "Notice: 'sigmas' is ignored for MODE='full' with TOKENIZER='${TOKENIZER}'." >&2
    else
      echo "Notice: 'sigmas' is ignored for MODE='direct' with ANALYZER='${ANALYZER}'." >&2
    fi
  fi
  sigmas=( "na" )
elif [ -z "${sigmas+x}" ] || [ "${#sigmas[@]}" -eq 0 ]; then
  echo "Error: '${CONFIG_FILE}' must define a non-empty array for 'sigmas'." >&2
  exit 1
fi

if [ -z "${refines+x}" ] || [ "${#refines[@]}" -eq 0 ]; then
  if [ "${MODE}" = "direct" ]; then
    if [ "${ANALYZER}" = "value-variance" ]; then
      refines=( char )
    else
      refines=( original )
    fi
  else
    echo "Error: '${CONFIG_FILE}' must define a non-empty array for 'refines' when MODE='full'." >&2
    exit 1
  fi
fi

# Resolve little-endian flag: auto disables -e for NEMEZERO (zeros tokenizer)
resolve_endian_flag() {
  local fn="$1"
  case "${USE_LITTLE_ENDIAN}" in
    0|false|no|off)
      echo ""
      ;;
    1|true|yes|on)
      get_trace_endian "${fn}"
      ;;
    auto)
      if [ "${MODE}" = "full" ] && [ "${TOKENIZER}" = "zeros" ]; then
        echo ""
      else
        get_trace_endian "${fn}"
      fi
      ;;
  esac
}

# Build the exact command array for both dry-run display and execution
build_eval_cmd() {
  local ref="$1"
  local sig="$2"
  local layer="$3"
  local endian="$4"
  local out_dir="$5"
  local fn="$6"

  cmd=( uv run scripts/nemesys_eval.py "${MODE}" )
  if [ "${MODE}" = "full" ]; then
    [ "${TOKENIZER}" != "nemesys" ] && cmd+=( --tokenizer "${TOKENIZER}" )
    [ "${uses_sigma}" -eq 1 ] && [ "${sig}" != "na" ] && cmd+=( -s "${sig}" )
  else
    [ "${ANALYZER}" != "bcdg" ] && cmd+=( -a "${ANALYZER}" )
    [ "${uses_sigma}" -eq 1 ] && [ "${sig}" != "na" ] && cmd+=( -s "${sig}" )
  fi
  [ -n "${layer}" ] && cmd+=( ${layer} )
  [ -n "${endian}" ] && cmd+=( ${endian} )
  cmd+=( -f "${ref}" -o "${out_dir}" )
  if [ -n "${EXTRA_ARGS+x}" ] && [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    cmd+=( "${EXTRA_ARGS[@]}" )
  fi
  cmd+=( "${fn}" )
}

# Derive default report naming and combine mode from MODE and TOKENIZER
if [ "${MODE}" = "direct" ]; then
  prefix="${REPORT_PREFIX:-nemesys}"
  kind="${REPORT_KIND:-direct}"
  seq_base="${REPORT_SEQ_BASE:-199}"
  combine_mode="nemesys-fms"
  mode_summary="direct (analyzer=${ANALYZER})"
elif [ "${TOKENIZER}" = "zeros" ]; then
  prefix="${REPORT_PREFIX:-zeropca}"
  kind="${REPORT_KIND:-refinement}"
  seq_base="${REPORT_SEQ_BASE:-349}"
  combine_mode="nemesys"
  mode_summary="full (tokenizer=${TOKENIZER})"
else
  prefix="${REPORT_PREFIX:-nemesys}"
  kind="${REPORT_KIND:-refinement}"
  seq_base="${REPORT_SEQ_BASE:-499}"
  combine_mode="nemesys"
  mode_summary="full (tokenizer=${TOKENIZER})"
fi

total_runs=$(( ${#refines[@]} * ${#sigmas[@]} * ${#input[@]} ))

init_output_dir "${prefix}" "${prefix}-*-${kind}-*" "${seq_base}" "${kind}"

print_banner \
  "Mode               : ${mode_summary}" \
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
        endian=$(resolve_endian_flag "${fn}")

        bn=$(basename -- "${fn}")
        strippedname="${bn%.*}"
        trace_out="${report}/${strippedname}"
        log_file="${report}/${strippedname}_${ref}_s${sig}.log"

        build_eval_cmd "${ref}" "${sig}" "${layer}" "${endian}" "${trace_out}" "${fn}"

        printf "[%3d/%-3d] ref=%-18s sig=%-4s layer=%-4s endian=%-2s trace=%s\n" \
          "${idx}" "${total_runs}" "${ref}" "${sig}" "${layer:---}" "${endian:---}" "${fn}"
        printf "         cmd: %s >> %s 2>&1\n" "${cmd[*]}" "${log_file}"
        ((idx++))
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
      endian=$(resolve_endian_flag "${fn}")

      bn=$(basename -- "${fn}")
      strippedname="${bn%.*}"
      trace_out="${report}/${strippedname}"
      log_file="${report}/${strippedname}_${ref}_s${sig}.log"

      build_eval_cmd "${ref}" "${sig}" "${layer}" "${endian}" "${trace_out}" "${fn}"

      header="=== NEMESYS Evaluation Run ===
Mode:        ${mode_summary}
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

# Collect any fallback diagnostic PDF emitted to the global reports folder
if [ -f "reports/knee-exception.pdf" ]; then
  mv "reports/knee-exception.pdf" "${report}/" 2>/dev/null || true
fi

finish_report "${combine_mode}"
