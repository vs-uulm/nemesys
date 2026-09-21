#!/usr/bin/env python3
"""
Combine condition statistics and subcluster parameter files across subfolders
into consolidated *-combined.csv files.
"""

import argparse
import sys
from os.path import isdir

from nemere.core.reportCombiner import combine_condition_statistics, DEFAULT_CONDITION_STATS_FILES


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Combine individual condition and subcluster CSV files into consolidated *-combined.csv files."
    )
    parser.add_argument(
        "basefolder",
        nargs="?",
        default="reports",
        help="Base folder whose subfolders are to be traversed (default: 'reports')."
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress informational output."
    )
    args = parser.parse_args()

    if not isdir(args.basefolder):
        print(f"Error: Base folder '{args.basefolder}' is not a directory.", file=sys.stderr)
        return 1

    try:
        combined = combine_condition_statistics(args.basefolder)
    except Exception as err:
        print(f"Error combining condition statistics: {err}", file=sys.stderr)
        return 1

    if not combined and not args.quiet:
        print(f"No condition CSV files found to combine in '{args.basefolder}'.")
    elif not args.quiet:
        for stem, path in combined.items():
            print(f"Combined {stem} -> {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
