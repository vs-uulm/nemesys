#!/usr/bin/env bash
#
# Combine PCA refinement condition statistics and subcluster parameter files
# across evaluation subdirectories into consolidated *-combined.csv files.
#

set -euo pipefail

show_help() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS] [TARGET_DIR]

Combine individual PCA condition and subcluster parameter CSV files located across
subdirectories of TARGET_DIR into consolidated *-combined.csv files.

Options:
  -h, --help    Show this help message
  -q, --quiet   Suppress informational output

Arguments:
  TARGET_DIR    Target report directory to search (default: current directory or 'reports')
EOF
}

QUIET=0
TARGET_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      show_help
      exit 0
      ;;
    -q|--quiet)
      QUIET=1
      shift
      ;;
    -*)
      echo "Error: Unknown option '$1'." >&2
      show_help >&2
      exit 1
      ;;
    *)
      if [[ -z "${TARGET_DIR}" ]]; then
        TARGET_DIR="$1"
      else
        echo "Error: Unexpected positional argument '$1'." >&2
        exit 1
      fi
      shift
      ;;
  esac
done

TARGET_DIR="${TARGET_DIR:-.}"

if [ ! -d "${TARGET_DIR}" ]; then
  echo "Error: Target directory '${TARGET_DIR}' does not exist." >&2
  exit 1
fi

CSV_FILES=(
  "pca-conditions-a"
  "pca-conditions-e1"
  "pca-conditions-e2"
  "pca-conditions-f"
  "pca-conditions-g"
  "subcluster-parameters"
  "subcluster-overview"
  "padded-range-cutting"
)

combined_count=0

for fn in "${CSV_FILES[@]}"; do
  infn="${fn}.csv"
  outfn="${TARGET_DIR}/${fn}-combined.csv"

  matching_files=()
  while IFS= read -r file; do
    [ -n "$file" ] && matching_files+=("$file")
  done < <(find "${TARGET_DIR}" -type f -name "${infn}" ! -name "*-combined.csv" 2>/dev/null || true)

  if [ ${#matching_files[@]} -eq 0 ]; then
    continue
  fi

  header=""
  for mf in "${matching_files[@]}"; do
    header=$(awk '/^(trace|inference)/ {print; exit}' "$mf")
    [ -n "$header" ] && break
  done

  temp_data=$(mktemp)
  for mf in "${matching_files[@]}"; do
    awk '!/^(trace|inference)/' "$mf" >> "$temp_data"
  done

  if [ -s "$temp_data" ]; then
    if [ -n "$header" ]; then
      printf '%s\n' "$header" > "$outfn"
      cat "$temp_data" >> "$outfn"
    else
      cat "$temp_data" > "$outfn"
    fi
    if [ "$QUIET" -eq 0 ]; then
      echo "Combined ${#matching_files[@]} file(s) into: ${outfn}"
    fi
    ((combined_count++)) || true
  fi
  rm -f "$temp_data"
done

if [ "$QUIET" -eq 0 ] && [ "$combined_count" -eq 0 ]; then
  echo "No matching condition CSV files found to combine in '${TARGET_DIR}'."
fi

exit 0
