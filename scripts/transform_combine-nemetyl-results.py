#!/usr/bin/env python3
"""
Collect and combine messagetype-combined-cluster-statistics.csv files from multiple independent
NEMETYL evaluation runs into a single consolidated Excel file.
"""

import argparse
import sys
from os.path import isdir

from tabulate import tabulate
from nemere.core.reportCombiner import (
    combine_nemetyl_results,
    DEFAULT_NEMETYL_CSV_INPUT,
    DEFAULT_NEMETYL_XLS_OUTPUT,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"Combine multiple {DEFAULT_NEMETYL_CSV_INPUT} files in subfolders into one {DEFAULT_NEMETYL_XLS_OUTPUT} "
                    "in the given base folder."
    )
    parser.add_argument(
        "basefolder",
        nargs="?",
        default="reports",
        help="Base folder whose subfolders are to be traversed (default: 'reports')."
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help=f"Target XLS output file path (default: <basefolder>/{DEFAULT_NEMETYL_XLS_OUTPUT})."
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Overwrite existing output XLS file if present."
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Do not print tabulated table to stdout."
    )
    args = parser.parse_args()

    if not isdir(args.basefolder):
        print(f"Error: Base folder '{args.basefolder}' is not a directory.", file=sys.stderr)
        return 1

    try:
        headers, rows, out_file = combine_nemetyl_results(
            base_folder=args.basefolder,
            output_path=args.output,
            overwrite=args.force or (args.output is not None)
        )
    except FileExistsError as err:
        print(f"Error: {err} Use --force to overwrite.", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"Error combining results: {err}", file=sys.stderr)
        return 1

    if not rows:
        print(f"No {DEFAULT_NEMETYL_CSV_INPUT} files with content found in '{args.basefolder}'.", file=sys.stderr)
        return 2

    if not args.quiet:
        print(tabulate(rows, headers=headers, tablefmt="pipe"))

    if out_file:
        print(f"Successfully wrote combined report to: {out_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
