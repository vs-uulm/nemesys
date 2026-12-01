#!/usr/bin/env python3
"""
Production CLI for running NEMESYS / NEMEPCA on unknown protocols without ground truth.

Consolidates the former unknown-protocol reference scripts:
  - ``nemesys.py`` (WOOT 2018)  -> ``nemesys.py -f original -s 0.6 <pcap>``
  - ``nemepca.py`` (CNS 2022)   -> ``nemesys.py <pcap>`` (default: ``-f emzcPCAmocoSF -s 1.2``)

For dissertation evaluation runs against tshark dissectors and paper figures, see
``scripts/nemesys_eval.py``.
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import islice
from os.path import isfile
from typing import List, Optional, Sequence

from nemere.core import reportFolder as defaultReportFolder
from nemere.core import reportWriter
from nemere.core.evaluationHelpers import StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TOP_LAYER
from nemere.core.symbol import Symbol
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.pipeline import (
    DEFAULT_PRODUCTION_REFINEMENT,
    REFINEMENT_METHODS,
    add_common_cli_args,
    is_pca_refinement,
    run_cached_pipeline,
    run_direct_segmentation,
)
from nemere.inference.segmentHandler import symbols_from_segments
from nemere.inference.templates import ClusterAutoconfException
from nemere.visualization.simplePrint import SegmentPrinter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Infer network message formats from a PCAP trace of an unknown protocol "
            "using NEMESYS / NEMEPCA (without ground-truth dissectors)."
        )
    )
    add_common_cli_args(
        parser,
        default_layer=TOP_LAYER,
        default_sigma=None,
        sigma_help=(
            "Sigma for Gaussian smoothing in NEMESYS BCDG segmentation "
            "(default: 1.2 for PCA refinements, 0.6 for non-PCA refinements)."
        ),
    )
    parser.add_argument(
        "-f", "--refinement",
        choices=REFINEMENT_METHODS,
        default=DEFAULT_PRODUCTION_REFINEMENT,
        help=f"Segment refinement method (default: {DEFAULT_PRODUCTION_REFINEMENT}).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable DistanceCalculator filesystem caching (only applies to PCA refinements).",
    )
    parser.add_argument(
        "--no-tikz",
        action="store_true",
        help="Skip writing inferredMessages.tikz visualization file.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Optional directory for generated output files (TikZ, cluster CSVs, run metadata).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    use_pca = is_pca_refinement(args.refinement)
    sigma = args.sigma if args.sigma is not None else (1.2 if use_pca else 0.6)

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    collected_subclusters = []
    relevant_subclusters = []
    dc = None

    if use_pca:
        filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
        try:
            result = run_cached_pipeline(
                args.pcapfilename,
                filechecker,
                tokenizer="nemesys",
                sigma=sigma,
                layer=args.layer,
                refinement=args.refinement,
                little_endian=args.littleendian,
                dissect_groundtruth=False,
                disable_cache=args.no_cache,
                header_only=args.header_only,
            )
        except ClusterAutoconfException as exc:
            print(
                "Initial clustering of the segments in the trace failed. "
                "The protocol in this trace cannot be inferred. "
                "The original exception message was:\n",
                exc,
                file=sys.stderr,
            )
            return 10

        specimens = result.specimens
        segmentsPerMsg = result.raw_messages
        refinedPerMsg = result.refined_messages
        dc = result.dc
        collected_subclusters = result.collected_subclusters
        print(f"Segmented and refined in {result.refinement_time:.3f}s")

        pca_relocators = [a.similar_segments for a in collected_subclusters if isinstance(a, RelocatePCA)]
        if pca_relocators:
            relevant_subclusters, _eigen_vnv, _scree_knees = RelocatePCA.filter_relevant_clusters(pca_relocators)

        report_ts_dir = filechecker.report_with_timestamp(result.refinement_title)
        if collected_subclusters:
            reportWriter.write_subcluster_overview(
                collected_subclusters,
                dc,
                report_ts_dir,
                filechecker.pcapstrippedname,
                relevant_subclusters=relevant_subclusters,
            )
            reportWriter.write_segment_clusters_csv(
                collected_subclusters,
                report_ts_dir,
                filechecker.pcapstrippedname,
            )
        filechecker.write_report_metadata(result.from_cache.dccachefn if result.from_cache.is_loaded else None)
        tikz_folder = args.output_dir or report_ts_dir
    else:
        print("Load messages...")
        if args.header_only:
            from nemere.core.headerOnlyLoader import HeaderOnlySpecimenLoader
            specimens = HeaderOnlySpecimenLoader(args.pcapfilename, layer=args.layer)
        else:
            specimens = SpecimenLoader(args.pcapfilename, layer=args.layer)
        print("Segment messages...")
        direct = run_direct_segmentation(
            specimens,
            analyzer="bcdg",
            sigma=sigma,
            little_endian=args.littleendian,
            refinement=args.refinement,
        )
        segmentsPerMsg = direct.raw_messages
        refinedPerMsg = direct.refined_messages
        print(f"Segmented and refined in {direct.refinement_time:.3f}s")
        tikz_folder = args.output_dir or defaultReportFolder

    symbols: Optional[List[Symbol]] = (
        symbols_from_segments(segmentsPerMsg) if segmentsPerMsg is not None else None
    )
    refinedSymbols: List[Symbol] = symbols_from_segments(refinedPerMsg)

    # Output visualization of at most 100 messages on terminal and short messages into TikZ file
    segprint = SegmentPrinter(refinedPerMsg)
    segprint.to_console(islice(specimens.message_pool.keys(), 100))
    if not args.no_tikz:
        short_msgs = islice((msg for msg in specimens.message_pool.keys() if len(msg.data) < 200), 100)
        segprint.to_tikz_file(short_msgs, folder=tikz_folder)

    if args.interactive:
        import IPython

        print("\nAccess inferred symbols via variables: symbols, refinedSymbols")
        print("Access inferred message segments via variables: segmentsPerMsg, refinedPerMsg\n")
        IPython.embed()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
